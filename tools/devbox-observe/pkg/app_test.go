package app

import (
	"bytes"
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
