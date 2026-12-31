// Package app serializes only closed observations, never input or compiler diagnostics.
package app

import (
	"encoding/json"
	"fmt"
	"io"

	"github.com/mediusfy/pydantic_agents/tools/devbox-observe/internal/analysis"
)

const maxSource = 64 << 10

// Observe reads one self-contained Go fixture and emits one source-free JSON object.
func Observe(in io.Reader, out io.Writer) error {
	data, err := io.ReadAll(io.LimitReader(in, maxSource+1))
	if err != nil {
		return fmt.Errorf("read fixture: %w", err)
	}
	signals := analysis.Unknown()
	if len(data) <= maxSource {
		signals = analysis.Analyze(data)
	}
	payload := struct {
		SchemaVersion int      `json:"schema_version"`
		Language      string   `json:"language"`
		Mandatory     []string `json:"mandatory_task_ids"`
		Optional      []string `json:"optional_task_ids"`
		analysis.Signals
	}{1, "go", []string{"go_test"}, []string{"go_race"}, signals}
	if err := json.NewEncoder(out).Encode(payload); err != nil {
		return fmt.Errorf("write observations: %w", err)
	}

	return nil
}
