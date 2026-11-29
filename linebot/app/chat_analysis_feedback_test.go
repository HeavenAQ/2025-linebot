package app

import (
	"strings"
	"testing"

	"github.com/HeavenAQ/nstc-linebot-2025/api/db"
	"github.com/HeavenAQ/nstc-linebot-2025/commons"
)

func TestChatAnalysisPromptUsesUpdatedIndividualFeedbackAndScoringEvidence(t *testing.T) {
	work := db.Work{AINote: "這支原始影片轉體超限扣0.63分。", GradingOutcome: commons.GradingOutcome{TotalGrade: 79.37, GradingDetails: []commons.GradingDetail{{Description: "轉體", Grade: 18.63, Maximum: 20}}}, Diagnostics: map[string]float64{"smash_sideways_base_points": 19.26, "smash_sideways_points": 18.63, "smash_sideways_penalty": .63, "smash_sideways_upper_deducted": 1, "latency_pose_seconds": 20}}
	got := chatAnalysisPrompt(db.AnalysisJob{Skill: "smash", WorkDate: "2026-11-17-10-00", Question: "轉體怎麼改？"}, work)
	for _, required := range []string{work.AINote, "總分：79.4", "少 1.37 分", `"smash_sideways_penalty":0.63`, "轉體怎麼改？"} {
		if !strings.Contains(got, required) {
			t.Errorf("missing saved attempt context %q", required)
		}
	}
	if strings.Contains(got, "這次沒有另外產生") || strings.Contains(got, "latency_pose_seconds") {
		t.Fatalf("incorrect saved feedback context %q", got)
	}
}

func TestChatAnalysisPromptRetainsLegacyFallbackWithoutInventingEvidence(t *testing.T) {
	got := chatAnalysisPrompt(db.AnalysisJob{}, db.Work{})
	if !strings.Contains(got, "這次沒有另外產生") || !strings.Contains(got, "請說明這次動作") || strings.Contains(got, "轉體實際計分量測") {
		t.Fatalf("unexpected legacy attempt context %q", got)
	}
}
