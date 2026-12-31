package main

import (
	"bytes"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestSourceFreeCLI(t *testing.T) {
	bin := filepath.Join(t.TempDir(), "observe")
	build, err := exec.CommandContext(t.Context(), "go", "build", "-o", bin, ".").CombinedOutput()
	require.NoError(t, err, string(build))
	for _, tt := range []struct{ name, fixture, signals string }{
		{"shared", "package fixture;var privateCounter int;func change(){go func(){privateCounter++}(); privateCounter++}", `"go_concurrency":"present","touches_shared_state":"present","write_synchronization":"not_observed"`},
		{"invalid", "private source never returned", `"go_concurrency":"unknown","touches_shared_state":"unknown","write_synchronization":"unknown"`},
		{"oversize", "package fixture; //" + strings.Repeat("x", 65536), `"go_concurrency":"unknown","touches_shared_state":"unknown","write_synchronization":"unknown"`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cmd := exec.CommandContext(t.Context(), bin)
			cmd.Stdin = bytes.NewBufferString(tt.fixture)
			output, err := cmd.CombinedOutput()
			require.NoError(t, err)
			require.JSONEq(t, `{"schema_version":1,"language":"go","mandatory_task_ids":["go_test"],"optional_task_ids":["go_race"],`+tt.signals+"}", string(output))
		})
	}
}
