// Command devbox-observe accepts one synthetic fixture on stdin.
package main

import (
	"fmt"
	"os"

	app "github.com/mediusfy/pydantic_agents/tools/devbox-observe/pkg"
)

func main() {
	if err := app.Observe(os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "observation failed:", err)
		os.Exit(1)
	}
}
