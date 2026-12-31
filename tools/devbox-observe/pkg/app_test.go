package app

import (
	"bytes"
	"encoding/json"
	"io"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/stretchr/testify/require"
)

func TestObserve(t *testing.T) {
	var out bytes.Buffer
	err := Observe(strings.NewReader("package fixture; func f(){go func(){local:=1;local++}()}"), &out)
	require.NoError(t, err)
	require.JSONEq(t, `{"schema_version":1,"language":"go","mandatory_task_ids":["go_test"],"optional_task_ids":["go_race"],"go_concurrency":"present","touches_shared_state":"absent","write_synchronization":"not_applicable"}`, out.String())
	require.ErrorIs(t, Observe(iotest.ErrReader(io.ErrUnexpectedEOF), io.Discard), io.ErrUnexpectedEOF)
}

type closedWriter struct{}

func (closedWriter) Write([]byte) (int, error) { return 0, io.ErrClosedPipe }

func TestWriteFailure(t *testing.T) {
	require.ErrorIs(t, Observe(strings.NewReader(""), closedWriter{}), io.ErrClosedPipe)
}

func TestObserveSourceLimit(t *testing.T) {
	const prefix = "package fixture //"
	tests := []struct {
		name string
		size int
		want string
	}{
		{"exactly 64 KiB", 65536, "absent"},
		{"one byte over", 65537, "unknown"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			input := prefix + strings.Repeat("x", tt.size-len(prefix))
			var out bytes.Buffer
			require.NoError(t, Observe(strings.NewReader(input), &out))
			var result struct {
				Concurrent string `json:"go_concurrency"`
			}
			require.NoError(t, json.Unmarshal(out.Bytes(), &result))
			require.Equal(t, tt.want, result.Concurrent)
		})
	}
}
