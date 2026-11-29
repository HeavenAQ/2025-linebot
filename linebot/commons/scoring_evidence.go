package commons

import "math"

func SidewaysScoringDiagnostics(diagnostics map[string]float64) map[string]float64 {
	var evidence map[string]float64
	for _, name := range []string{
		"base_assessed", "upper_assessed", "upper_held", "upper_deducted",
		"base_points", "points", "penalty", "ratio", "nominal_ratio",
		"start_frame", "end_frame", "peak_frame",
		"shoulder_peak_degrees", "stance_peak_degrees", "relative_peak_degrees",
		"shoulder_simultaneous_degrees", "stance_simultaneous_degrees", "relative_simultaneous_degrees",
	} {
		key := "smash_sideways_" + name
		value, ok := diagnostics[key]
		if !ok || math.IsNaN(value) || math.IsInf(value, 0) {
			continue
		}
		if evidence == nil {
			evidence = make(map[string]float64)
		}
		evidence[key] = value
	}
	return evidence
}
