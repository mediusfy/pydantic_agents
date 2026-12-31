package analysis

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestAnalyze(t *testing.T) {
	tests := []struct {
		name, source string
		want         Signals
	}{
		{"shared", "var n int; func run(){go func(){n++}(); n++}", Signals{present, present, unprotected}},
		{"independent", "func run(){go func(){n:=0;n++}()}", Signals{present, absent, irrelevant}},
		{"sequential", "func run(){n:=0;n++}", Signals{absent, absent, irrelevant}},
		{"syntax", "func broken", Unknown()},
		{"types", "func run(){missing++}", Unknown()},
		{"forbidden import", `import "os"; func run(){os.Exit(1)}`, Unknown()},
		{"alias", "func run(){n:=0;p:=&n;go func(){*p++}()}", Signals{present, unknown, unknown}},
		{"indirect", "func run(){go run()}", Signals{present, unknown, unknown}},
		{"shadowing", "var n int;func run(){go func(){n:=0;n++}()}", Signals{present, absent, irrelevant}},
		{"mutex", `import "sync";var mu sync.Mutex;var n int;func run(){go func(){mu.Lock();n++;mu.Unlock()}()}`, Signals{present, present, observed}},
		{"atomic", `import a "sync/atomic";var n int64;func run(){go func(){a.AddInt64(&n,1)}()}`, Signals{present, present, observed}},
		{"mixed", `import "sync";var mu sync.Mutex;var n int;func run(){go func(){mu.Lock();n++;mu.Unlock();n++}()}`, Signals{present, present, unprotected}},
		{"later mutex", `import "sync";var n int;func run(){go func(){mu.Lock();n++;mu.Unlock()}()};var mu sync.Mutex`, Signals{present, present, observed}},
		{"negative call", "var n int;func mutate() int {n++;return n};func run(){go func(){local:=-mutate(); _=local}()}", Signals{present, unknown, unknown}},
		{"negative literal", "func run(){go func(){local:=-1; _=local}()}", Signals{present, absent, irrelevant}},
		{"captured read", "var n int;func run(){go func(){_=n}();n++}", Signals{present, unknown, unknown}},
		{"unpaired", `import "sync";var mu sync.Mutex;var n int;func run(){go func(){mu.Lock();n++}()}`, Signals{present, unknown, unknown}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) { require.Equal(t, tt.want, Analyze([]byte("package fixture\n"+tt.source))) })
	}
}
