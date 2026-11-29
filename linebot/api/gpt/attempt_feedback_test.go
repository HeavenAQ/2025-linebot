package gpt

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/HeavenAQ/nstc-linebot-2025/commons"
)

func TestCoachRequestContainsAllBelowFullCriteriaAndStoredAttemptEvidence(t *testing.T) {
	server := &toolServer{}
	client := testClient(t, server)
	lookups := 0
	_, err := client.CoachWithTools(context.Background(), nil, "這次為什麼扣分？", "殺球", []commons.SkillScore{{
		Date: "2026-11-17-10-00", TotalGrade: 79.37,
		Details: []commons.GradingDetail{
			{Description: "預備", Grade: 4, Maximum: 5},
			{Description: "轉體", Grade: 18.63, Maximum: 20},
			{Description: "雙手平衡", Grade: 3, Maximum: 5},
			{Description: "手肘前推", Grade: 16, Maximum: 20},
			{Description: "手腕", Grade: 21, Maximum: 30},
			{Description: "收拍", Grade: 16.74, Maximum: 20},
		},
		AINote:      "此支原始影片的轉體超限，保守倍數為1.03。",
		Diagnostics: map[string]float64{"smash_sideways_upper_deducted": 1, "smash_sideways_penalty": .63, "latency_pose_seconds": 42},
	}}, []Tool{{Name: "get_attempt", Parameters: map[string]any{"type": "object", "properties": map[string]any{}}, Handler: func(context.Context, string) (string, error) { lookups++; return "{}", nil }}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if lookups != 0 || len(server.requests) != 1 {
		t.Fatalf("unexpected repeat lookup or request: %d %d", lookups, len(server.requests))
	}
	raw, _ := json.Marshal(server.requests[0]["input"])
	input := string(raw)
	for _, required := range []string{"預備：4.00/5.00，少 1.00 分", "轉體：18.63/20.00，少 1.37 分", "雙手平衡：3.00/5.00，少 2.00 分", "手肘前推：16.00/20.00，少 4.00 分", "手腕：21.00/30.00，少 9.00 分", "收拍：16.74/20.00，少 3.26 分", "此支原始影片", "smash_sideways_penalty"} {
		if !strings.Contains(input, required) {
			t.Errorf("request lost %q", required)
		}
	}
	if strings.Contains(input, "latency_pose_seconds") {
		t.Fatal("runtime telemetry appeared as grading evidence")
	}
	instructions, _ := server.requests[0]["instructions"].(string)
	for _, required := range []string{"每個未滿分", "upper_held=1", "upper_deducted=1", "不要再呼叫工具重複查詢", "不得捏造角度"} {
		if !strings.Contains(instructions, required) {
			t.Errorf("missing grounding instruction %q", required)
		}
	}
}

func TestLegacyAttemptFeedbackDoesNotInventAnUpperPenalty(t *testing.T) {
	if got := StoredAttemptFeedback("  ", nil); got != "" {
		t.Fatalf("unexpected missing feedback %q", got)
	}
	got := StoredAttemptFeedback("原來的個別回饋。", nil)
	if !strings.Contains(got, "原來的個別回饋") || strings.Contains(got, "轉體實際計分量測") {
		t.Fatalf("unexpected legacy context %q", got)
	}
}
