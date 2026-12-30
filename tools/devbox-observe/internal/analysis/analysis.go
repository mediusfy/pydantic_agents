// Package analysis recognizes a small subset of self-contained Go fixtures.
package analysis

import (
	"go/ast"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
)

const (
	present     = "present"
	absent      = "absent"
	unknown     = "unknown"
	observed    = "observed"
	unprotected = "not_observed"
	irrelevant  = "not_applicable"
)

// Signals contains only enumerated observations.
type Signals struct {
	Concurrent string `json:"go_concurrency"`
	Shared     string `json:"touches_shared_state"`
	Protection string `json:"write_synchronization"`
}

// Unknown represents incomplete analysis.
func Unknown() Signals { return Signals{unknown, unknown, unknown} }

// Analyze never executes the input. Only standard synchronization imports are supported.
func Analyze(data []byte) Signals {
	set := token.NewFileSet()
	file, err := parser.ParseFile(set, "", data, parser.SkipObjectResolution)
	if err != nil {
		return Unknown()
	}
	for _, imp := range file.Imports {
		if imp.Path.Value != `"sync"` && imp.Path.Value != `"sync/atomic"` {
			return Unknown()
		}
	}
	info := &types.Info{Uses: make(map[*ast.Ident]types.Object), Defs: make(map[*ast.Ident]types.Object)}
	cfg := types.Config{Importer: importer.Default()}
	if _, err := cfg.Check("fixture", set, []*ast.File{file}, info); err != nil {
		return Unknown()
	}
	scan := collector{info: info, signals: Signals{absent, absent, irrelevant}}
	ast.Inspect(file, func(n ast.Node) bool {
		if launch, ok := n.(*ast.GoStmt); ok {
			scan.signals.Concurrent = present
			scan.launch(launch)
			return false
		}
		return true
	})
	if scan.uncertain {
		return Signals{present, unknown, unknown}
	}

	return scan.signals
}

type collector struct {
	info      *types.Info
	signals   Signals
	uncertain bool
}

func (c *collector) launch(stmt *ast.GoStmt) {
	fn, ok := stmt.Call.Fun.(*ast.FuncLit)
	if !ok || len(stmt.Call.Args) > 0 || len(fn.Type.Params.List) > 0 {
		c.uncertain = true
		return
	}
	var lock types.Object
	for _, s := range fn.Body.List {
		switch item := s.(type) {
		case *ast.AssignStmt:
			for _, lhs := range item.Lhs {
				c.write(fn, lhs, lock != nil)
			}
			for _, rhs := range item.Rhs {
				c.checkExpr(fn, rhs)
			}
		case *ast.IncDecStmt:
			c.write(fn, item.X, lock != nil)
		case *ast.ExprStmt:
			lock = c.call(fn, item.X, lock)
		case *ast.DeclStmt:
			c.checkExpr(fn, item)
		default:
			c.uncertain = true
		}
	}
	if lock != nil {
		c.uncertain = true
	}
}

func (c *collector) checkExpr(fn *ast.FuncLit, expr ast.Node) {
	ast.Inspect(expr, func(n ast.Node) bool {
		switch v := n.(type) {
		case *ast.CallExpr, *ast.FuncLit, *ast.StarExpr:
			c.uncertain = true
		case *ast.UnaryExpr:
			if v.Op != token.AND {
				return true
			}
			c.uncertain = true
		case *ast.Ident:
			// A captured read may overlap an outer write we cannot classify.
			if obj, ok := c.info.Uses[v].(*types.Var); ok && outside(fn, obj) {
				c.uncertain = true
			}
		default:
			return true
		}
		return false
	})
}

func outside(fn *ast.FuncLit, obj types.Object) bool {
	return obj.Pos() < fn.Pos() || obj.Pos() >= fn.End()
}

func (c *collector) write(fn *ast.FuncLit, expr ast.Expr, protected bool) {
	id, ok := expr.(*ast.Ident)
	if !ok {
		c.uncertain = true
		return
	}
	obj := c.info.ObjectOf(id)
	if obj == nil || !outside(fn, obj) {
		return
	}
	c.signals.Shared = present
	if !protected {
		c.signals.Protection = unprotected
	} else if c.signals.Protection != unprotected {
		c.signals.Protection = observed
	}
}

func (c *collector) call(fn *ast.FuncLit, expr ast.Expr, lock types.Object) types.Object {
	call, ok := expr.(*ast.CallExpr)
	if !ok {
		c.uncertain = true
		return nil
	}
	sel, ok := call.Fun.(*ast.SelectorExpr)
	if !ok {
		c.uncertain = true
		return nil
	}
	name, ok := sel.X.(*ast.Ident)
	if !ok {
		c.uncertain = true
		return nil
	}
	obj := c.info.ObjectOf(name)
	if pkg, ok := obj.(*types.PkgName); ok && pkg.Imported().Path() == "sync/atomic" && len(call.Args) > 0 {
		ref, ok := call.Args[0].(*ast.UnaryExpr)
		if ok && ref.Op == token.AND && len(call.Args) > 1 {
			c.write(fn, ref.X, true)
			for _, arg := range call.Args[1:] {
				c.checkExpr(fn, arg)
			}
			return lock
		}
	}
	if obj != nil && outside(fn, obj) && obj.Type().String() == "sync.Mutex" {
		if sel.Sel.Name == "Lock" && lock == nil {
			return obj
		}
		if sel.Sel.Name == "Unlock" && lock == obj {
			return nil
		}
	}
	c.uncertain = true
	return nil
}
