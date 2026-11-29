package commons

import (
	"math"
	"testing"
)

func TestSidewaysScoringDiagnosticsKeepsOnlyFiniteMeasuredEvidence(t *testing.T) {
	evidence := SidewaysScoringDiagnostics(map[string]float64{
		"smash_sideways_base_assessed": 1, "smash_sideways_upper_held": 1,
		"smash_sideways_penalty": 0, "smash_sideways_ratio": math.NaN(),
		"smash_sideways_nominal_ratio": math.Inf(1),
		"smash_sideways_unrecognized":  7, "latency_llm_inference_seconds": 10,
	})
	if len(evidence) != 3 || evidence["smash_sideways_upper_held"] != 1 {
		t.Fatalf("unexpected measured evidence: %v", evidence)
	}
	if SidewaysScoringDiagnostics(nil) != nil {
		t.Fatal("legacy missing evidence should remain absent")
	}
}
