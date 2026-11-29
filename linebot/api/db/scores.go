package db

import (
	"fmt"
	"sort"
	"strings"

	"github.com/HeavenAQ/nstc-linebot-2025/commons"
)

// GetRecentSkillScores returns the learner's graded attempts for a skill,
// newest first. A limit of zero or less returns every attempt. An empty or
// missing portfolio is not an error: the learner simply has no scores yet.
func (client *FirestoreClient) GetRecentSkillScores(userID, skill string, limit int) ([]commons.SkillScore, error) {
	user, err := client.GetUserData(userID)
	if err != nil {
		return nil, err
	}
	return RecentSkillScores(user, skill, limit), nil
}

func RecentSkillScores(user *UserData, skill string, limit int) []commons.SkillScore {
	return recentSkillScores(user.Portfolio.GetSkillPortfolio(strings.ToLower(strings.TrimSpace(skill))), limit)
}

// SkillOrder is the order skills are reported in, so a learner's history reads
// the same way every week regardless of Go's map iteration. It is derived from
// the skill enum so the two cannot drift apart.
var SkillOrder = [...]string{
	Serve.String(),
	Smash.String(),
	Clear.String(),
	Lift.String(),
}

// LearningHistory returns every skill the learner has attempted, newest scores
// first, skipping skills with no attempts. One read serves all four skills.
func (client *FirestoreClient) LearningHistory(userID string, limit int) ([]commons.SkillHistory, error) {
	user, err := client.GetUserData(userID)
	if err != nil {
		return nil, err
	}
	return learningHistory(user, limit), nil
}

func learningHistory(user *UserData, limit int) []commons.SkillHistory {
	history := make([]commons.SkillHistory, 0, len(SkillOrder))
	for _, skill := range SkillOrder {
		scores := recentSkillScores(user.Portfolio.GetSkillPortfolio(skill), limit)
		if len(scores) == 0 {
			continue
		}
		history = append(history, commons.SkillHistory{Skill: skill, Scores: scores})
	}
	return history
}

func recentSkillScores(portfolio map[string]Work, limit int) []commons.SkillScore {
	scores := make([]commons.SkillScore, 0, len(portfolio))
	for key, work := range portfolio {
		if work.AnalysisStatus != "" && work.AnalysisStatus != "completed" {
			continue
		}
		scores = append(scores, commons.SkillScore{
			Date:        key,
			TotalGrade:  work.GradingOutcome.TotalGrade,
			ScoreStatus: work.GradingOutcome.ScoreStatus,
			Details:     work.GradingOutcome.GradingDetails,
			AINote:      strings.TrimSpace(work.AINote),
			Diagnostics: commons.SidewaysScoringDiagnostics(work.Diagnostics),
		})
	}

	// Newest first. Keys that predate the current layout sort last rather than
	// failing the whole lookup, since a summary is still worth producing.
	sort.Slice(scores, func(i, j int) bool {
		left, leftErr := ParseWorkTime(scores[i].Date)
		right, rightErr := ParseWorkTime(scores[j].Date)
		switch {
		case leftErr == nil && rightErr == nil:
			return left.After(right)
		case leftErr == nil:
			return true
		case rightErr == nil:
			return false
		default:
			return scores[i].Date > scores[j].Date
		}
	})

	if limit > 0 && len(scores) > limit {
		scores = scores[:limit]
	}
	return scores
}

// ScoreFingerprint identifies a set of scores well enough to tell whether a
// cached summary was written before or after the learner's latest attempt.
func ScoreFingerprint(scores []commons.SkillScore) string {
	if len(scores) == 0 {
		return ""
	}
	parts := make([]string, 0, len(scores))
	for _, score := range scores {
		parts = append(parts, fmt.Sprintf("%s:%.2f", score.Date, score.TotalGrade))
	}
	return strings.Join(parts, "|")
}
