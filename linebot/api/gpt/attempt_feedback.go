package gpt

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"github.com/HeavenAQ/nstc-linebot-2025/commons"
)

func StoredAttemptFeedback(note string, diagnostics map[string]float64) string {
	var b strings.Builder
	if note = strings.TrimSpace(note); note != "" {
		b.WriteString("[該次儲存的個別回饋]\n" + note)
	}
	if evidence := commons.SidewaysScoringDiagnostics(diagnostics); len(evidence) > 0 {
		raw, _ := json.Marshal(evidence)
		if b.Len() > 0 {
			b.WriteString("\n")
		}
		b.WriteString("[該次轉體實際計分量測，JSON]\n" + string(raw))
	}
	return b.String()
}

func writeStoredScoreFeedback(b *strings.Builder, scores []commons.SkillScore) {
	for _, score := range scores {
		b.WriteString("\n[個別評分說明 " + score.Date + "]")
		for _, detail := range score.Details {
			loss := detail.Maximum - detail.Grade
			if detail.Maximum > 0 && detail.Grade >= 0 && loss > 0 && !math.IsInf(loss, 0) && !math.IsNaN(loss) {
				b.WriteString(fmt.Sprintf("\n- %s：%.2f/%.2f，少 %.2f 分", detail.Description, detail.Grade, detail.Maximum, loss))
			}
		}
		if feedback := StoredAttemptFeedback(score.AINote, score.Diagnostics); feedback != "" {
			b.WriteString("\n" + feedback)
		}
	}
}
