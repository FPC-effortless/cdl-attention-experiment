import Lake
open Lake DSL

package facpa where

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.27.0"

lean_lib FACPA where
  srcDir := "proofs"
