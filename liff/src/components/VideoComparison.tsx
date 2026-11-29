'use client'

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Captions, Maximize2, Pause, Play, RotateCcw } from 'lucide-react'

import AutoHeight from '@/components/ui/auto-height'
import { Button } from '@/components/ui/button'
import { Segmented } from '@/components/ui/segmented'
import { expertMotionWindow } from '@/lib/expertAlignment'
import { useCheckpointLoop } from '@/components/useCheckpointLoop'
import { checkpointReplayMarker } from '@/lib/checkpointPlayback'
import { isSameAnalysis } from '@/lib/playbackExpiry'
import { hasAnalysisRender, playsAnalysisRender, type StudentSource } from '@/lib/studentClip'
import type { CoachingCue, PhaseMarker, PlaybackResponse } from '@/types'

type ViewMode = 'both' | 'student' | 'expert'

const VIEW_OPTIONS = [
  { value: 'both', label: '雙畫面' },
  { value: 'student', label: '同學' },
  { value: 'expert', label: '專家' }
] as const satisfies readonly { value: ViewMode; label: string }[]

const SOURCE_OPTIONS = [
  { value: 'coach', label: '教練建議版' },
  { value: 'analysis', label: '分析原片' }
] as const satisfies readonly { value: StudentSource; label: string }[]

interface VideoComparisonProps {
  playback: PlaybackResponse
  /** A video failed to load, typically because its signed URL expired. */
  onMediaError?: () => void
}

/**
 * Where the players were when their signed URLs were replaced. A new src makes
 * the element load from scratch at 0 and paused, so each video that changed
 * is put back here once its metadata arrives.
 */
interface RestorePoint {
  student: number | null
  expert: number | null
  resume: boolean
}

/** What the caption is saying right now: a correction, or the current phase. */
interface Caption {
  title: string
  body: string
  live: boolean
}

interface PauseInterval {
  start: number
  end: number
  duration: number
  position: number
  cue: CoachingCue
}

interface SyncBarrier {
  studentSeconds: number
  expertSeconds: number
  checkpointId: string | null
  terminal: boolean
}

const clamp = (value: number) => Math.min(1, Math.max(0, value))

/** How often the scrubber's React state follows the playhead, in ms. */
const PROGRESS_STATE_INTERVAL = 66

/** Roughly one rendered frame at 30 fps. */
const SYNC_BARRIER_EPSILON_SECONDS = 1 / 30

/**
 * Slack for deciding a checkpoint has been reached, in normalized position.
 * A frame of the 64-frame timeline is about 0.016, so this is well inside one.
 */
const CHECKPOINT_REACHED_EPSILON = 0.002

/** Portrait phone footage, used until a video reports its real dimensions. */
const FALLBACK_RATIO = 3 / 4

/** A video's own aspect ratio, preferring what the element actually loaded. */
const videoRatio = (element: HTMLVideoElement, current: number) =>
  element.videoWidth > 0 && element.videoHeight > 0
    ? element.videoWidth / element.videoHeight
    : current

const metadataRatio = (width: number, height: number) =>
  width > 0 && height > 0 ? width / height : FALLBACK_RATIO

const formatTime = (seconds: number) => {
  if (!Number.isFinite(seconds)) return '0:00'
  const rounded = Math.max(0, Math.floor(seconds))
  return `${Math.floor(rounded / 60)}:${String(rounded % 60).padStart(2, '0')}`
}

export default function VideoComparison({ playback, onMediaError }: VideoComparisonProps) {
  const studentRef = useRef<HTMLVideoElement>(null)
  const expertRef = useRef<HTMLVideoElement>(null)
  const playingRef = useRef(false)
  const barriersRef = useRef<SyncBarrier[]>([])
  const barrierIndexRef = useRef(0)
  const lastProgressAtRef = useRef(0)
  const previousViewModeRef = useRef<ViewMode>('both')
  const [playing, setPlaying] = useState(false)
  const [progress, setProgress] = useState(0)
  const [expertProgress, setExpertProgress] = useState(0)
  const [studentDuration, setStudentDuration] = useState(playback.student_video.duration_seconds)
  const [expertDuration, setExpertDuration] = useState(playback.expert.video.duration_seconds)
  const [viewMode, setViewMode] = useState<ViewMode>('both')
  const [studentSource, setStudentSource] = useState<StudentSource>('coach')
  const loop = useCheckpointLoop(studentRef, expertRef, playingRef, viewMode, setPlaying)
  const stopCheckpointLoop = loop.stop
  const studentOnly = viewMode === 'student'
  // Without the plain render there is nothing to switch to, so the choice is
  // hidden and the coach's version plays as before.
  const analysisRenderReady = hasAnalysisRender(playback)
  const unpaused = playsAnalysisRender({
    source: studentSource,
    loopActive: loop.selection !== null,
    hasAnalysisRender: analysisRenderReady
  })
  const studentMedia = unpaused ? playback.skeleton_overlay_video : playback.student_video
  const studentSrc = studentMedia.signed_url
  const expertSrc = playback.expert.video.signed_url

  // Playback is re-fetched before its signed URLs expire, which hands back the
  // same analysis with new URLs. The positions have to be read before React
  // puts the new src on the elements — by the time any effect runs, loading has
  // already reset them to 0 — so the swap is noticed here, during render. Only
  // a re-signed URL counts: a change of attempt starts over, and switching to
  // the skeleton overlay (same playback, different clip) is handled by the
  // checkpoint loop.
  const restoreRef = useRef<RestorePoint | null>(null)
  // The places saved at the last re-sign. A replacement URL that fails to load
  // leaves its element at 0, so the next re-sign goes back to these instead.
  const lastPlaceRef = useRef<RestorePoint | null>(null)
  const renderedRef = useRef({ playback, unpaused, studentSrc, expertSrc })
  const rendered = renderedRef.current
  if (rendered.playback !== playback) {
    const studentChanged = rendered.studentSrc !== studentSrc
    const expertChanged = rendered.expertSrc !== expertSrc
    if (!isSameAnalysis(rendered.playback, playback)) {
      restoreRef.current = null
      lastPlaceRef.current = null
    } else if (rendered.unpaused === unpaused && (studentChanged || expertChanged)) {
      // A second re-sign before the first finished loading keeps the place
      // saved the first time; the element itself is still at 0.
      const pending = restoreRef.current
      const last = lastPlaceRef.current
      const place = (
        track: 'student' | 'expert',
        changed: boolean,
        video: HTMLVideoElement | null
      ) => {
        const saved = pending?.[track] ?? null
        if (!changed || saved !== null) return saved
        if (video && video.readyState > 0) return video.currentTime
        return last?.[track] ?? video?.currentTime ?? null
      }
      restoreRef.current = {
        student: place('student', studentChanged, studentRef.current),
        expert: place('expert', expertChanged, expertRef.current),
        resume: pending?.resume ?? playingRef.current
      }
      lastPlaceRef.current = { ...restoreRef.current }
    }
  }
  renderedRef.current = { playback, unpaused, studentSrc, expertSrc }
  const [captionsOn, setCaptionsOn] = useState(true)
  const [caption, setCaption] = useState<Caption | null>(null)
  const [activeCheckpointId, setActiveCheckpointId] = useState<string | null>(null)
  const [studentRatio, setStudentRatio] = useState(() =>
    metadataRatio(playback.student_video.width, playback.student_video.height)
  )
  const [expertRatio, setExpertRatio] = useState(() =>
    metadataRatio(playback.expert.video.width, playback.expert.video.height)
  )
  const [activeCue, setActiveCue] = useState<CoachingCue | null>(playback.coaching_cues[0] ?? null)
  const expertOnly = viewMode === 'expert'

  const pauses = useMemo<PauseInterval[]>(() => {
    if (unpaused) return []
    const unique = new Map<number, CoachingCue>()
    for (const cue of playback.coaching_cues) {
      const current = unique.get(cue.normalized_frame)
      if (!current || cue.pause_duration_seconds > current.pause_duration_seconds) {
        unique.set(cue.normalized_frame, cue)
      }
    }
    return [...unique.values()]
      .sort((a, b) => a.student_timestamp_seconds - b.student_timestamp_seconds)
      .map(cue => ({
        start: cue.student_timestamp_seconds,
        end: cue.student_timestamp_seconds + cue.pause_duration_seconds,
        duration: cue.pause_duration_seconds,
        position: clamp(cue.normalized_position),
        cue
      }))
  }, [playback.coaching_cues, unpaused])

  const totalPauseDuration = useMemo(
    () => pauses.reduce((total, pause) => total + pause.duration, 0),
    [pauses]
  )
  const motionDuration = Math.max(0.01, studentDuration - totalPauseDuration)
  const { start: expertMotionStart, end: expertMotionEnd } = expertMotionWindow(
    expertDuration,
    playback.expert.motion_start_seconds,
    playback.expert.motion_end_seconds
  )
  const expertMotionSpan = Math.max(0.01, expertMotionEnd - expertMotionStart)

  const expertTimeFromMotionProgress = useCallback(
    (position: number) => expertMotionStart + clamp(position) * expertMotionSpan,
    [expertMotionSpan, expertMotionStart]
  )

  const pauseAtTime = useCallback(
    (time: number) => pauses.find(pause => time >= pause.start && time < pause.end),
    [pauses]
  )

  const resetBarrierCursor = useCallback((studentSeconds: number, expertSeconds: number) => {
    const barriers = barriersRef.current
    let next = 0
    let checkpointId: string | null = barriers[0]?.checkpointId ?? null
    while (next < barriers.length) {
      const barrier = barriers[next]
      const studentReached = studentSeconds >= barrier.studentSeconds - SYNC_BARRIER_EPSILON_SECONDS
      const expertReached = expertSeconds >= barrier.expertSeconds - SYNC_BARRIER_EPSILON_SECONDS
      if (!studentReached || !expertReached) break
      if (barrier.checkpointId) checkpointId = barrier.checkpointId
      next += 1
    }
    barrierIndexRef.current = next
    setActiveCheckpointId(checkpointId)
  }, [])

  // The caption always says where the stroke is. A correction takes it over for
  // the two-second pause it occupies, and outside those the checkpoint the
  // playhead has reached holds the line — so it reads as a commentary that runs
  // to the end of the motion, rather than freezing on whichever correction
  // happened to come last.
  const updateCaption = useCallback(
    (studentTime: number, position: number) => {
      const live = pauseAtTime(studentTime)
      if (live) {
        setCaption({ title: live.cue.title, body: live.cue.feedback, live: true })
        return
      }
      // Listed in scoring order, not stroke order, so the checkpoint reached is
      // the furthest the playhead has passed, not the last in the list. The
      // tolerance covers seeks landing a hair short (0.3650794 → 0.3650625),
      // which on an exact test named the checkpoint before.
      let reached: PhaseMarker | null = null
      for (const marker of playback.timeline) {
        if (marker.normalized_position > position + CHECKPOINT_REACHED_EPSILON) continue
        if (!reached || marker.normalized_position >= reached.normalized_position) reached = marker
      }
      setCaption(reached ? { title: reached.label, body: '', live: false } : null)
    },
    [pauseAtTime, playback.timeline]
  )

  const updateExpertCaption = useCallback(
    (seconds: number) => {
      let reached: PhaseMarker | null = null
      for (const marker of playback.expert.timeline) {
        if (marker.timestamp_seconds > seconds + 1 / 120) continue
        if (!reached || marker.timestamp_seconds >= reached.timestamp_seconds) reached = marker
      }
      if (reached) setActiveCheckpointId(reached.id)
      setCaption(reached ? { title: reached.label, body: '', live: false } : null)
    },
    [playback.expert.timeline]
  )

  const motionProgressFromStudentTime = useCallback(
    (time: number) => {
      let completedPauseDuration = 0
      for (const pause of pauses) {
        if (time < pause.start) break
        if (time < pause.end) return pause.position
        completedPauseDuration += pause.duration
      }
      return clamp((time - completedPauseDuration) / motionDuration)
    },
    [motionDuration, pauses]
  )

  const studentTimeFromMotionProgress = useCallback(
    (position: number) => {
      let time = clamp(position) * motionDuration
      for (const pause of pauses) {
        if (pause.position < position - 0.0001) time += pause.duration
      }
      return Math.min(studentDuration, time)
    },
    [motionDuration, pauses, studentDuration]
  )

  const coordinatePlayback = useCallback(
    (studentTime: number) => {
      const student = studentRef.current
      const expert = expertRef.current
      if (!student || !expert || expertMotionEnd <= expertMotionStart || !playingRef.current) return
      student.playbackRate = 1
      expert.playbackRate = 1

      const barriers = barriersRef.current
      let next = barrierIndexRef.current
      while (next < barriers.length) {
        const barrier = barriers[next]
        const studentReached =
          student.currentTime >= barrier.studentSeconds - SYNC_BARRIER_EPSILON_SECONDS ||
          student.ended
        const expertReached =
          expert.currentTime >= barrier.expertSeconds - SYNC_BARRIER_EPSILON_SECONDS
        if (!studentReached || !expertReached) break
        if (barrier.checkpointId) setActiveCheckpointId(barrier.checkpointId)
        next += 1
      }
      barrierIndexRef.current = next

      if (next >= barriers.length) {
        student.pause()
        expert.pause()
        playingRef.current = false
        setPlaying(false)
        setProgress(1)
        setExpertProgress(1)
        return
      }

      const barrier = barriers[next]
      const studentReached =
        student.currentTime >= barrier.studentSeconds - SYNC_BARRIER_EPSILON_SECONDS ||
        student.ended
      const expertReached =
        expert.currentTime >= barrier.expertSeconds - SYNC_BARRIER_EPSILON_SECONDS

      if (studentReached && !expertReached) {
        if (!barrier.terminal && Math.abs(student.currentTime - barrier.studentSeconds) > 0.001) {
          student.currentTime = barrier.studentSeconds
        }
        student.pause()
        if (expert.paused) void expert.play().catch(() => undefined)
        return
      }
      if (expertReached && !studentReached) {
        if (Math.abs(expert.currentTime - barrier.expertSeconds) > 0.001) {
          expert.currentTime = barrier.expertSeconds
        }
        expert.pause()
        if (student.paused && !student.ended) void student.play().catch(() => undefined)
        return
      }

      if (student.paused && !student.ended) void student.play().catch(() => undefined)
      if (pauseAtTime(studentTime)) expert.pause()
      else if (expert.paused) void expert.play().catch(() => undefined)
    },
    [expertMotionEnd, expertMotionStart, pauseAtTime]
  )

  const seek = useCallback(
    (position: number, cue?: CoachingCue) => {
      loop.stop()
      const next = clamp(position)
      const student = studentRef.current
      const expert = expertRef.current
      const studentTime = cue?.student_timestamp_seconds ?? studentTimeFromMotionProgress(next)
      const expertTime = expertTimeFromMotionProgress(next)
      if (student) student.currentTime = studentTime
      if (expert && expertMotionEnd > expertMotionStart) {
        expert.currentTime = expertTime
      }
      setProgress(next)
      setExpertProgress(next)
      resetBarrierCursor(studentTime, expertTime)
      if (cue) {
        setActiveCue(cue)
        setCaption({ title: cue.title, body: cue.feedback, live: true })
      } else {
        updateCaption(studentTime, next)
      }
    },
    [
      expertMotionEnd,
      expertMotionStart,
      expertTimeFromMotionProgress,
      resetBarrierCursor,
      studentTimeFromMotionProgress,
      updateCaption,
      loop
    ]
  )

  const setPlayback = useCallback(
    (shouldPlay: boolean) => {
      const student = studentRef.current
      const expert = expertRef.current
      if (!expert || (!expertOnly && !student)) return
      playingRef.current = shouldPlay
      setPlaying(shouldPlay)
      if (!shouldPlay) {
        student?.pause()
        expert.pause()
        return
      }
      if (loop.selection || studentOnly) {
        if (studentOnly) expert.pause()
        if (viewMode !== 'expert' && student) {
          if (student.ended && !loop.selection) student.currentTime = 0
          void student.play().catch(() => {
            playingRef.current = false
            setPlaying(false)
          })
        }
        if (viewMode !== 'student') void expert.play().catch(() => undefined)
        return
      }
      if (expertOnly) {
        student?.pause()
        expert.playbackRate = 1
        if (
          expert.currentTime < expertMotionStart ||
          expert.currentTime >= expertMotionEnd - 1 / 120
        ) {
          expert.currentTime = expertMotionStart
          setProgress(0)
          setExpertProgress(0)
          updateExpertCaption(expertMotionStart)
        }
        void expert.play().catch(() => {
          playingRef.current = false
          setPlaying(false)
        })
        return
      }
      if (!student) return
      if (
        student.ended ||
        progress >= 0.999 ||
        expert.currentTime >= expertMotionEnd - SYNC_BARRIER_EPSILON_SECONDS
      ) {
        seek(0)
      } else {
        resetBarrierCursor(student.currentTime, expert.currentTime)
      }
      student.playbackRate = 1
      expert.playbackRate = 1
      if (expert.currentTime >= expertMotionEnd - 1 / 120) {
        expert.currentTime = expertMotionStart
      }
      void student.play().catch(() => {
        playingRef.current = false
        setPlaying(false)
      })
      if (!pauseAtTime(student.currentTime)) void expert.play().catch(() => undefined)
    },
    [
      expertMotionEnd,
      expertMotionStart,
      expertOnly,
      pauseAtTime,
      progress,
      loop,
      studentOnly,
      viewMode,
      resetBarrierCursor,
      seek,
      updateExpertCaption
    ]
  )

  // Following the playhead on `timeupdate` alone is too coarse to hold two
  // clips together: browsers fire it about four times a second, so the expert
  // spends most of playback correcting a drift it only just noticed. While
  // playing, sync runs every frame instead, and the scrubber's React state is
  // throttled separately so re-rendering does not ride at 60fps.
  const followPlayhead = useCallback(
    (force: boolean) => {
      // A video reloading after its URL was re-signed sits at 0 until it is
      // restored; following it now would drag the other video back with it.
      if (restoreRef.current) return
      if (loop.selection) {
        if (studentRef.current)
          setProgress(motionProgressFromStudentTime(studentRef.current.currentTime))
        if (expertRef.current)
          setExpertProgress(
            clamp((expertRef.current.currentTime - expertMotionStart) / expertMotionSpan)
          )
        setActiveCheckpointId(loop.selection.id)
        return
      }
      if (expertOnly) {
        const expert = expertRef.current
        if (!expert || expertMotionEnd <= expertMotionStart) return
        const seconds = Math.min(expertMotionEnd, Math.max(expertMotionStart, expert.currentTime))
        const next = clamp((seconds - expertMotionStart) / expertMotionSpan)
        const now = performance.now()
        if (force || now - lastProgressAtRef.current >= PROGRESS_STATE_INTERVAL) {
          lastProgressAtRef.current = now
          setExpertProgress(next)
        }
        updateExpertCaption(seconds)
        if (expert.currentTime >= expertMotionEnd - 1 / 120) {
          expert.pause()
          expert.currentTime = expertMotionEnd
          playingRef.current = false
          setPlaying(false)
          setProgress(1)
          setExpertProgress(1)
        }
        return
      }
      const student = studentRef.current
      if (!student) return
      if (studentOnly) {
        const next = motionProgressFromStudentTime(student.currentTime)
        const reached = playback.timeline
          .filter(marker => marker.normalized_position <= next + CHECKPOINT_REACHED_EPSILON)
          .sort((a, b) => b.normalized_position - a.normalized_position)[0]
        setActiveCheckpointId(reached?.id ?? null)
        setProgress(next)
        updateCaption(student.currentTime, next)
        if (student.ended) {
          playingRef.current = false
          setPlaying(false)
        }
        return
      }
      const next = motionProgressFromStudentTime(student.currentTime)
      const expert = expertRef.current
      const nextExpert = expert
        ? clamp((expert.currentTime - expertMotionStart) / expertMotionSpan)
        : expertProgress
      const now = performance.now()
      if (force || now - lastProgressAtRef.current >= PROGRESS_STATE_INTERVAL) {
        lastProgressAtRef.current = now
        setProgress(next)
        setExpertProgress(nextExpert)
      }
      coordinatePlayback(student.currentTime)
      updateCaption(student.currentTime, next)
    },
    [
      expertMotionEnd,
      expertMotionSpan,
      expertMotionStart,
      expertOnly,
      expertProgress,
      motionProgressFromStudentTime,
      coordinatePlayback,
      loop.selection,
      studentOnly,
      updateCaption,
      updateExpertCaption,
      playback.timeline
    ]
  )

  // Puts a reloaded video back where it was before its URL was re-signed. The
  // controls stay detached until every replaced video has finished seeking
  // there — driving the pair mid-seek pauses a play() that has not started yet
  // and drops the learner out of playback — then the pair is re-synchronized
  // from those places and, if it was playing, resumes through the ordinary
  // play path.
  const restoreResignedVideo = useCallback(
    (track: 'student' | 'expert', video: HTMLVideoElement) => {
      const point = restoreRef.current
      const saved = point?.[track]
      if (!point || saved === null || saved === undefined) return false
      video.currentTime = Number.isFinite(video.duration) ? Math.min(video.duration, saved) : saved
      point[track] = null
      if (point.student !== null || point.expert !== null) return true
      const videos = [studentRef.current, expertRef.current].filter(
        (item): item is HTMLVideoElement => item !== null
      )
      const events = ['seeked', 'loadeddata', 'canplay'] as const
      const settle = () => {
        const superseded = restoreRef.current !== point
        if (!superseded && videos.some(item => item.seeking || item.readyState < 2)) return
        videos.forEach(item => events.forEach(name => item.removeEventListener(name, settle)))
        if (superseded) return
        restoreRef.current = null
        resetBarrierCursor(
          studentRef.current?.currentTime ?? 0,
          expertRef.current?.currentTime ?? expertMotionStart
        )
        if (point.resume) setPlayback(true)
        else followPlayhead(true)
      }
      videos.forEach(item => events.forEach(name => item.addEventListener(name, settle)))
      settle()
      return true
    },
    [expertMotionStart, followPlayhead, resetBarrierCursor, setPlayback]
  )

  // A failed load cannot be restored; stop waiting so the controls follow
  // playback again, and let the page fetch fresh URLs.
  const handleMediaError = useCallback(() => {
    restoreRef.current = null
    onMediaError?.()
  }, [onMediaError])

  useEffect(() => {
    if (!playing) return
    let frame = requestAnimationFrame(function step() {
      followPlayhead(false)
      frame = requestAnimationFrame(step)
    })
    return () => cancelAnimationFrame(frame)
  }, [followPlayhead, playing])

  const resetForAnalysisRef = useRef(playback)
  useEffect(() => {
    // Re-signed URLs for the attempt already on screen are not a new attempt:
    // keep the learner's place, loop and captions.
    const previous = resetForAnalysisRef.current
    resetForAnalysisRef.current = playback
    if (previous !== playback && isSameAnalysis(previous, playback)) return
    playingRef.current = false
    stopCheckpointLoop()
    setPlaying(false)
    setProgress(0)
    setExpertProgress(0)
    barrierIndexRef.current = 0
    setActiveCheckpointId(null)
    setStudentDuration(playback.student_video.duration_seconds)
    setExpertDuration(playback.expert.video.duration_seconds)
    setActiveCue(playback.coaching_cues[0] ?? null)
    setCaption(null)
    setStudentRatio(metadataRatio(playback.student_video.width, playback.student_video.height))
    setExpertRatio(metadataRatio(playback.expert.video.width, playback.expert.video.height))
  }, [playback, stopCheckpointLoop])

  const showStudent = viewMode !== 'expert'
  const showExpert = viewMode !== 'student'

  // Watching the expert alone means reading the expert's stroke, so the
  // timeline switches to that expert's own checkpoints: same criteria as the
  // student's -- both timelines come from the skill's qualitative feedback
  // rules, marker for marker -- but timed where this expert reaches each one.
  // Analyses recorded before checkpoint alignment carry no expert timeline, and
  // those keep the student's axis.
  const expertTimeline =
    playback.expert.timeline.length === playback.timeline.length ? playback.expert.timeline : null
  const onExpertAxis = viewMode === 'expert' && expertTimeline !== null
  const expertAxisPosition = useCallback(
    (seconds: number) => clamp((seconds - expertMotionStart) / expertMotionSpan),
    [expertMotionSpan, expertMotionStart]
  )

  const checkpoints = useMemo(() => {
    // The expert defines the canonical phase sequence. A learner can perform
    // checkpoints late, early, or out of order; the student timestamps below
    // are seek targets only and must never reorder the UI.
    const source = expertTimeline ?? playback.timeline
    return source
      .map(marker => {
        const studentMarker = playback.timeline.find(candidate => candidate.id === marker.id)
        const expertMarker = playback.expert.timeline.find(candidate => candidate.id === marker.id)
        return {
          id: marker.id,
          label: marker.label,
          position: clamp(studentMarker?.normalized_position ?? marker.normalized_position),
          studentPosition: clamp(studentMarker?.normalized_position ?? marker.normalized_position),
          // The feedback video inserts GPT freeze frames. Phase timestamps are
          // deliberately pause-free, so map through the same clock conversion
          // as the student scrubber before seeking or synchronizing.
          studentSeconds: studentMarker
            ? studentTimeFromMotionProgress(studentMarker.normalized_position)
            : undefined,
          expertSeconds: expertMarker?.timestamp_seconds,
          expertPosition: expertMarker
            ? expertAxisPosition(expertMarker.timestamp_seconds)
            : clamp(marker.normalized_position),
          expertOrderSeconds: expertMarker?.timestamp_seconds ?? marker.timestamp_seconds
        }
      })
      .sort((left, right) => left.expertOrderSeconds - right.expertOrderSeconds)
  }, [
    expertAxisPosition,
    expertTimeline,
    playback.expert.timeline,
    playback.timeline,
    studentTimeFromMotionProgress
  ])

  const syncBarriers = useMemo<SyncBarrier[]>(() => {
    let previousStudent = 0
    let previousExpert = expertMotionStart
    const barriers: SyncBarrier[] = []
    for (const marker of checkpoints) {
      if (marker.studentSeconds === undefined || marker.expertSeconds === undefined) continue
      const barrier: SyncBarrier = {
        // Student checkpoints can be detected out of canonical order. The UI
        // follows expert order, while cumulative maxima keep playback moving
        // forward without ever seeking either video backwards.
        studentSeconds: Math.max(previousStudent, marker.studentSeconds),
        expertSeconds: Math.max(previousExpert, marker.expertSeconds),
        checkpointId: marker.id,
        terminal: false
      }
      previousStudent = barrier.studentSeconds
      previousExpert = barrier.expertSeconds
      barriers.push(barrier)
    }
    barriers.push({
      studentSeconds: studentDuration,
      expertSeconds: expertMotionEnd,
      checkpointId: checkpoints.at(-1)?.id ?? null,
      terminal: true
    })
    return barriers
  }, [checkpoints, expertMotionEnd, expertMotionStart, studentDuration])

  useEffect(() => {
    barriersRef.current = syncBarriers
    resetBarrierCursor(
      studentRef.current?.currentTime ?? 0,
      expertRef.current?.currentTime ?? expertMotionStart
    )
  }, [expertMotionStart, resetBarrierCursor, syncBarriers])

  const seekCheckpoint = useCallback(
    (marker: (typeof checkpoints)[number]) => {
      const sm = playback.timeline.find(item => item.id === marker.id)
      const em = playback.expert.timeline.find(item => item.id === marker.id)
      if (sm && em) {
        loop.start(
          marker.id,
          marker.label,
          checkpointReplayMarker(sm, playback.timeline),
          em,
          playback.skeleton_overlay_video?.duration_seconds || studentDuration,
          expertMotionStart,
          expertMotionEnd
        )
        setActiveCheckpointId(marker.id)
        return
      }
      const student = studentRef.current
      const expert = expertRef.current
      if (student && marker.studentSeconds !== undefined) {
        student.currentTime = Math.min(studentDuration, Math.max(0, marker.studentSeconds))
      }
      if (expert && marker.expertSeconds !== undefined) {
        expert.currentTime = Math.min(
          expertMotionEnd,
          Math.max(expertMotionStart, marker.expertSeconds)
        )
      }
      setProgress(marker.studentPosition)
      setExpertProgress(marker.expertPosition)
      resetBarrierCursor(
        marker.studentSeconds ?? student?.currentTime ?? 0,
        marker.expertSeconds ?? expert?.currentTime ?? expertMotionStart
      )
      setActiveCheckpointId(marker.id)
      setCaption({ title: marker.label, body: '', live: false })
    },
    [
      expertMotionEnd,
      expertMotionStart,
      resetBarrierCursor,
      studentDuration,
      playback.timeline,
      playback.expert.timeline,
      playback.skeleton_overlay_video?.duration_seconds,
      loop
    ]
  )

  const seekExpertTrack = useCallback(
    (position: number) => {
      loop.stop()
      const seconds = expertMotionStart + clamp(position) * expertMotionSpan
      const expert = expertRef.current
      if (expert) {
        expert.playbackRate = 1
        expert.currentTime = seconds
      }
      setExpertProgress(clamp(position))
      if (expertOnly) updateExpertCaption(seconds)
    },
    [expertMotionSpan, expertMotionStart, expertOnly, updateExpertCaption, loop]
  )

  useEffect(() => {
    // Metadata changes (especially the expert's exact duration arriving after
    // Play) also recompute the expert motion window. They must not be treated as
    // a tab switch: doing so paused both videos immediately after playback began.
    if (previousViewModeRef.current === viewMode) return
    previousViewModeRef.current = viewMode
    loop.stop()
    const student = studentRef.current
    const expert = expertRef.current
    student?.pause()
    expert?.pause()
    playingRef.current = false
    setPlaying(false)
    if (expertOnly && expert) {
      const seconds = Math.min(
        expertMotionEnd,
        Math.max(expertMotionStart, expert.currentTime || expertMotionStart)
      )
      expert.playbackRate = 1
      expert.currentTime = seconds
      setProgress(expertAxisPosition(seconds))
      setExpertProgress(expertAxisPosition(seconds))
      updateExpertCaption(seconds)
    }
  }, [
    loop,
    expertAxisPosition,
    expertMotionEnd,
    expertMotionStart,
    expertOnly,
    updateExpertCaption,
    viewMode
  ])

  const isCurrentCheckpoint = (marker: (typeof checkpoints)[number]) =>
    marker.id === (activeCheckpointId ?? checkpoints[0]?.id)
  const checkpointDifferenceLabel = (marker: (typeof checkpoints)[number]) => {
    const difference = marker.studentPosition - marker.expertPosition
    if (Math.abs(difference) < 0.015) return '時機接近專家'
    return `同學${difference > 0 ? '較晚' : '較早'} ${Math.round(Math.abs(difference) * 100)}%`
  }

  return (
    // The player is a panel like any other: same surface, same border, same
    // radius. Only the video frames themselves are black, because footage needs
    // a neutral backing — everything around them belongs to the page.
    <section className="glass overflow-hidden rounded-xl text-card-foreground">
      <div className="flex items-start justify-between gap-3 p-4">
        <div className="min-w-0">
          <h2 className="text-base font-semibold tracking-tight">動作同步比較</h2>
          <p className="mt-1 truncate text-xs text-muted-foreground">
            {playback.handedness === 'left' ? '左手' : '右手'} · 專家 {playback.expert.display_name}{' '}
            · 骨架距離 {playback.expert.correction_distance.toFixed(3)}
          </p>
        </div>
        <div className="shrink-0 text-right">
          <span className="text-2xl font-semibold tabular-nums text-primary">
            {playback.grade.total_grade.toFixed(1)}
          </span>
          <span className="ml-1 text-xs text-muted-foreground">分</span>
        </div>
      </div>

      <div className="mx-4 mb-3 flex flex-col gap-2 sm:flex-row">
        <Segmented
          label="畫面模式"
          size="sm"
          options={VIEW_OPTIONS}
          value={viewMode}
          onChange={setViewMode}
          className="w-full sm:flex-1"
        />
        {analysisRenderReady && showStudent && (
          <Segmented
            label="同學影片版本"
            size="sm"
            options={SOURCE_OPTIONS}
            value={studentSource}
            onChange={setStudentSource}
            className="w-full sm:flex-1"
          />
        )}
      </div>

      {/* Both clips stay side by side at every width — comparing is the whole
          point, and stacking them on a phone puts the two halves of the
          comparison a scroll apart. Each frame takes its own video's aspect
          ratio, so the footage fills it exactly with no letterboxing. */}
      {loop.selection && (
        <div className="mx-4 mb-3 flex flex-wrap items-center gap-2 text-sm" role="status">
          <span>
            重播區間：{loop.selection.label}
            {(loop.selection.student.inferred || loop.selection.expert.inferred) &&
              '（舊紀錄使用檢查點附近片段）'}
          </span>
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              loop.stop()
              setPlayback(false)
            }}
          >
            返回完整影片
          </Button>
        </div>
      )}
      <AutoHeight className="mx-3">
        <div
          className={`grid gap-1.5 ${showStudent && showExpert ? 'grid-cols-2' : 'grid-cols-1'}`}
        >
          <div className={showStudent ? 'relative overflow-hidden rounded-lg' : 'hidden'}>
            <span className="absolute left-1.5 top-1.5 z-10 rounded bg-black/65 px-1.5 py-0.5 text-[11px] font-medium text-white backdrop-blur-sm">
              同學
            </span>
            <video
              ref={studentRef}
              src={studentSrc}
              // The first frame of the clip the student uploaded, so the frame
              // shows the stroke rather than an empty rectangle while the
              // video loads.
              poster={playback.thumbnail?.signed_url || undefined}
              className="w-full object-contain"
              style={{ aspectRatio: studentRatio }}
              playsInline
              muted
              preload="metadata"
              onLoadedMetadata={event => {
                setStudentDuration(event.currentTarget.duration)
                setStudentRatio(videoRatio(event.currentTarget, studentRatio))
                restoreResignedVideo('student', event.currentTarget)
              }}
              onError={handleMediaError}
              onTimeUpdate={() => {
                if (!expertOnly) followPlayhead(true)
              }}
              onEnded={() => {
                // In comparison mode the student may finish first. Keep the
                // controller alive so the expert can reach the same endpoint.
                if (expertOnly && !loop.selection) setPlayback(false)
                else followPlayhead(true)
              }}
              onClick={() => setPlayback(!playingRef.current)}
            />
          </div>
          <div className={showExpert ? 'relative overflow-hidden rounded-lg' : 'hidden'}>
            <span className="absolute left-1.5 top-1.5 z-10 rounded bg-black/65 px-1.5 py-0.5 text-[11px] font-medium text-white backdrop-blur-sm">
              專家
            </span>
            <video
              ref={expertRef}
              src={expertSrc}
              className="w-full object-contain"
              style={{ aspectRatio: expertRatio }}
              playsInline
              muted
              preload="metadata"
              onLoadedMetadata={event => {
                setExpertDuration(event.currentTarget.duration)
                setExpertRatio(videoRatio(event.currentTarget, expertRatio))
                if (restoreResignedVideo('expert', event.currentTarget)) return
                event.currentTarget.currentTime = Math.min(
                  event.currentTarget.duration,
                  Math.max(0, playback.expert.motion_start_seconds)
                )
              }}
              onTimeUpdate={() => {
                if (expertOnly) followPlayhead(true)
              }}
              onError={handleMediaError}
              onEnded={() => {
                if (expertOnly && !loop.selection) setPlayback(false)
              }}
              onClick={() => setPlayback(!playingRef.current)}
            />
          </div>
        </div>
      </AutoHeight>

      {/* The caption carries the AI's correction for the moment on screen. It
          sits under the frames rather than over them: at half a phone's width
          an overlay would cover the very joints it is talking about. */}
      <AutoHeight className="mx-3">
        {captionsOn ? (
          <div className="mt-1.5 rounded-lg bg-neutral-900 px-3 py-2.5 text-white">
            {caption ? (
              <>
                <p className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wide text-white/60">
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${caption.live ? 'bg-destructive' : 'bg-white/40'}`}
                  />
                  {caption.title}
                </p>
                {caption.body && <p className="mt-1 text-[15px] leading-6">{caption.body}</p>}
              </>
            ) : (
              <p className="text-[13px] leading-6 text-white/55">
                {expertOnly
                  ? '播放後會在這裡顯示專家技術檢核點'
                  : playback.coaching_cues.length > 0
                    ? '播放後會在這裡顯示 AI 提醒'
                    : '這次分析沒有需要修正的地方'}
              </p>
            )}
          </div>
        ) : null}
      </AutoHeight>

      <div className="p-4">
        <div className="relative space-y-3">
          {showStudent && showExpert && (
            <svg
              aria-hidden="true"
              viewBox="0 0 100 48"
              preserveAspectRatio="none"
              className="pointer-events-none absolute left-14 right-0 top-4 z-0 h-12 w-[calc(100%-3.5rem)] overflow-visible"
            >
              {checkpoints.map(marker => (
                <line
                  key={marker.id}
                  x1={marker.studentPosition * 100}
                  y1="0"
                  x2={marker.expertPosition * 100}
                  y2="48"
                  vectorEffect="non-scaling-stroke"
                  className="stroke-primary/30"
                  strokeWidth="1.5"
                  strokeDasharray="3 3"
                />
              ))}
            </svg>
          )}

          {showStudent && (
            <div className="relative z-10 flex h-9 items-center gap-2">
              <span className="w-12 shrink-0 text-xs font-semibold text-primary">同學</span>
              <div className="relative h-8 flex-1">
                <input
                  aria-label="同學動作時間軸"
                  type="range"
                  min="0"
                  max="1000"
                  value={Math.round(progress * 1000)}
                  onChange={event => seek(Number(event.target.value) / 1000)}
                  className="absolute inset-x-0 top-2 h-2 w-full cursor-pointer accent-primary"
                />
                {playback.coaching_cues.map((cue, index) => (
                  <button
                    key={`${cue.normalized_frame}-${index}`}
                    type="button"
                    title={cue.title}
                    aria-label={`前往問題：${cue.title}`}
                    onClick={() => seek(cue.normalized_position, cue)}
                    className="absolute top-0 h-4 w-4 -translate-x-2 rounded-full border-2 border-card bg-destructive"
                    style={{ left: `${clamp(cue.normalized_position) * 100}%` }}
                  />
                ))}
                {checkpoints.map((marker, index) => (
                  <button
                    key={marker.id}
                    type="button"
                    title={`同學：${marker.label}`}
                    aria-label={`前往同學與專家的${marker.label}`}
                    onClick={() => seekCheckpoint(marker)}
                    className="absolute top-0 z-10 flex h-5 w-5 -translate-x-1/2 items-center justify-center rounded-full border-2 border-card bg-primary text-[10px] font-semibold text-primary-foreground shadow-sm"
                    style={{ left: `${marker.studentPosition * 100}%` }}
                  >
                    {index + 1}
                  </button>
                ))}
              </div>
            </div>
          )}

          {showExpert && (
            <div className="relative z-10 flex h-9 items-center gap-2">
              <span className="w-12 shrink-0 text-xs font-semibold text-success">專家</span>
              <div className="relative h-8 flex-1">
                <input
                  aria-label="專家動作時間軸"
                  type="range"
                  min="0"
                  max="1000"
                  value={Math.round(expertProgress * 1000)}
                  onChange={event => seekExpertTrack(Number(event.target.value) / 1000)}
                  className="absolute inset-x-0 top-2 h-2 w-full cursor-pointer accent-success"
                />
                {checkpoints.map((marker, index) => (
                  <button
                    key={marker.id}
                    type="button"
                    title={`專家：${marker.label}`}
                    aria-label={`前往同學與專家的${marker.label}`}
                    onClick={() => seekCheckpoint(marker)}
                    className="absolute top-0 z-10 flex h-5 w-5 -translate-x-1/2 items-center justify-center rounded-full border-2 border-card bg-success text-[10px] font-semibold text-white shadow-sm"
                    style={{ left: `${marker.expertPosition * 100}%` }}
                  >
                    {index + 1}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="icon"
            title={playing ? '暫停' : '播放'}
            aria-label={playing ? '暫停' : '播放'}
            onClick={() => setPlayback(!playing)}
          >
            {playing ? <Pause size={18} /> : <Play size={18} />}
          </Button>
          <Button
            variant="outline"
            size="icon"
            title="重新播放"
            aria-label="重新播放"
            onClick={() => seek(0)}
          >
            <RotateCcw size={17} />
          </Button>
          <span className="ml-1 text-xs tabular-nums text-muted-foreground">
            {onExpertAxis
              ? `${formatTime(expertProgress * expertMotionSpan)} / ${formatTime(expertMotionSpan)}`
              : `${formatTime(studentTimeFromMotionProgress(progress))} / ${formatTime(studentDuration)}`}
          </span>
          <Button
            variant={captionsOn ? 'primary' : 'outline'}
            size="icon"
            className="ml-auto"
            title={captionsOn ? '關閉 AI 字幕' : '開啟 AI 字幕'}
            aria-label={captionsOn ? '關閉 AI 字幕' : '開啟 AI 字幕'}
            aria-pressed={captionsOn}
            onClick={() => setCaptionsOn(value => !value)}
          >
            <Captions size={17} />
          </Button>
          <Button
            variant="outline"
            size="icon"
            title={expertOnly ? '全螢幕查看專家影片' : '全螢幕查看同學影片'}
            aria-label={expertOnly ? '全螢幕查看專家影片' : '全螢幕查看同學影片'}
            onClick={() =>
              void (expertOnly ? expertRef.current : studentRef.current)?.requestFullscreen?.()
            }
          >
            <Maximize2 size={17} />
          </Button>
        </div>

        <div className="mt-3">
          <p className="mb-2 text-xs font-medium text-foreground">
            技術檢核點{onExpertAxis ? '（專家）' : ''}
          </p>
          <div className="flex snap-x gap-1 overflow-x-auto pb-2" aria-label="技術檢核點">
            {checkpoints.map((marker, index) => (
              <button
                key={marker.id}
                type="button"
                onClick={() => seekCheckpoint(marker)}
                className={`flex min-w-[9.5rem] snap-start items-center gap-2 border-b-2 px-1 py-2 text-left text-xs transition-colors ${
                  isCurrentCheckpoint(marker)
                    ? 'border-primary text-foreground'
                    : 'border-transparent text-muted-foreground'
                }`}
              >
                <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-success text-[10px] font-semibold text-white">
                  {index + 1}
                </span>
                <span className="leading-4">
                  <span className="block">{marker.label}</span>
                  <span className="mt-0.5 block text-[10px] font-normal text-muted-foreground">
                    {checkpointDifferenceLabel(marker)}
                  </span>
                </span>
              </button>
            ))}
          </div>
          {!onExpertAxis && pauses.length > 0 && (
            <span className="mt-1 flex items-center gap-1.5 text-[11px] text-muted-foreground">
              <span className="h-2 w-2 rounded-full bg-destructive" /> GPT 暫停點
            </span>
          )}
        </div>

        {!onExpertAxis && playback.overall_feedback.trim() && (
          <details className="mt-4 border-t border-border pt-4">
            <summary className="cursor-pointer text-sm font-semibold">
              這次的得分與練習建議
            </summary>
            <div className="mt-3 space-y-3 text-sm leading-6">
              {playback.overall_feedback.split(/\n+/).filter(Boolean).map((line, index) => (
                <p key={index}>{line}</p>
              ))}
            </div>
          </details>
        )}

        {/* Every correction as a full, tappable entry. The caption shows one at
            a time while playing; this is where a student reads them all without
            scrubbing the timeline to find each one. */}
        {!onExpertAxis && playback.coaching_cues.length > 0 && (
          <div className="mt-4 border-t border-border pt-4">
            <p className="eyebrow mb-2">AI 修正建議</p>
            <ul className="space-y-2">
              {playback.coaching_cues.map((cue, index) => {
                const isActive = activeCue === cue
                return (
                  <li key={`${cue.normalized_frame}-${index}`}>
                    <button
                      type="button"
                      onClick={() => seek(cue.normalized_position, cue)}
                      className={`w-full rounded-lg border p-3 text-left transition-colors ${
                        isActive ? 'border-destructive bg-destructive/5' : 'border-border'
                      }`}
                    >
                      <span className="flex items-baseline gap-2">
                        <span className="mt-0.5 h-2 w-2 shrink-0 rounded-full bg-destructive" />
                        <span className="text-sm font-semibold">{cue.title}</span>
                        <span className="ml-auto shrink-0 text-[11px] tabular-nums text-muted-foreground">
                          {formatTime(cue.student_timestamp_seconds)}
                        </span>
                      </span>
                      <span className="mt-1 block pl-4 text-sm leading-6 text-muted-foreground">
                        {cue.feedback}
                      </span>
                    </button>
                  </li>
                )
              })}
            </ul>
          </div>
        )}
      </div>
    </section>
  )
}
