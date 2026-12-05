//go:build ignore

// Command gen produces kernels_riscv64.s with go-asmgen: RVV 1.0 reduction
// kernels for the float32 dot product, sum and sum-of-squared-differences. The
// float64 reductions have no kernel (see kernels_riscv64.go).
//
// The kernels keep the running sum in VECTOR registers and reduce across lanes
// once, at the end. The previous form folded every strip into a scalar with an
// ordered reduction (VFREDOSUMVS) and carried it in F0: a serial chain of one
// reduction per strip. Here:
//
//   - the main loop loads four strips per trip and accumulates each into its
//     own register (V8..V11, VFMACCVV / VFADDVV), so four independent chains
//     hide the FMA latency;
//   - the tail strips (fewer than four, the last one short) go through one
//     accumulator (V8) under the TAIL-UNDISTURBED policy (VSETVLI ... TU, MA):
//     lanes at or beyond the granted vl keep their value, so a short last strip
//     adds only its own lanes;
//   - the four accumulators are folded as (V8+V9)+(V10+V11) and one unordered
//     reduction (VFREDUSUMVS) sums the lanes. The summation order is
//     unspecified, which the error bound in reduce_bound_test.go allows.
//
// Register plan: X10 a, X11 remaining count, X12 b, X13 AVL = -1 (asks for
// VLMAX), X14 vl, X15 bytes of one strip, X16 elements in four strips; V8..V11
// accumulators, V16..V19 a strips, V20..V23 b strips, V24..V27 differences,
// V12 reduction seed (lane 0 = 0), V13 reduction target; F0 = 0.
//
// Run: go run kernels_riscv64_gen.go
package main

import (
	"fmt"
	"os"

	"github.com/go-asmgen/asmgen/abi"
	"github.com/go-asmgen/asmgen/emit"
	"github.com/go-asmgen/asmgen/riscv64"
)

func dotSig(elem abi.Type) abi.Signature {
	return abi.LayoutArgs(
		[]abi.Arg{abi.Slice("a"), abi.Slice("b")},
		[]abi.Arg{abi.Scalar("ret", elem)},
	)
}

func sumSig(elem abi.Type) abi.Signature {
	return abi.LayoutArgs(
		[]abi.Arg{abi.Slice("a")},
		[]abi.Arg{abi.Scalar("ret", elem)},
	)
}

func main() {
	f := emit.NewFile("riscv64")
	f.Add(kernel("dot32RVV", true, dotOp).Func())
	f.Add(kernel("sum32RVV", false, sumOp).Func())
	f.Add(kernel("sumSqDiff32RVV", true, ssdOp).Func())
	if err := os.WriteFile("kernels_riscv64.s", []byte(f.String()), 0o644); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Println("wrote kernels_riscv64.s")
}

// op accumulates strip k (a in V16+k, b in V20+k) into accumulator acc.
type op func(b *riscv64.Builder, k int, acc string)

func va(k int) string  { return fmt.Sprintf("V%d", 16+k) }
func vb(k int) string  { return fmt.Sprintf("V%d", 20+k) }
func vd(k int) string  { return fmt.Sprintf("V%d", 24+k) }
func acc(k int) string { return fmt.Sprintf("V%d", 8+k) }

func dotOp(b *riscv64.Builder, k int, ac string) {
	b.Raw("VFMACCVV " + va(k) + ", " + vb(k) + ", " + ac) // ac += a*b
}

func sumOp(b *riscv64.Builder, k int, ac string) {
	b.Raw("VFADDVV " + va(k) + ", " + ac + ", " + ac) // ac += a
}

func ssdOp(b *riscv64.Builder, k int, ac string) {
	b.Raw("VFSUBVV " + vb(k) + ", " + va(k) + ", " + vd(k)). // d = a-b
									Raw("VFMACCVV " + vd(k) + ", " + vd(k) + ", " + ac) // ac += d*d
}

func kernel(name string, two bool, o op) *riscv64.Builder {
	var sig abi.Signature
	if two {
		sig = dotSig(abi.Float32)
	} else {
		sig = sumSig(abi.Float32)
	}
	b := riscv64.NewFunc(name, sig, 0)
	b.LoadArg("a_base", "X10").LoadArg("a_len", "X11")
	if two {
		b.LoadArg("b_base", "X12")
	}
	b.Raw("FMVWX X0, F0").
		Raw("MOV $-1, X13").
		Raw("VSETVLI X13, E32, M1, TA, MA, X14"). // X14 = VLMAX
		Raw("SLLI $2, X14, X15").                 // bytes of one strip
		Raw("SLLI $2, X14, X16")                  // elements in four strips
	for k := 0; k < 4; k++ {
		b.Raw("VFMVVF F0, " + acc(k))
	}
	b.Label("big").
		Raw("BLT X11, X16, small")
	for k := 0; k < 4; k++ {
		b.Raw("VLE32V (X10), " + va(k)).Raw("ADD X15, X10, X10")
		if two {
			b.Raw("VLE32V (X12), " + vb(k)).Raw("ADD X15, X12, X12")
		}
	}
	for k := 0; k < 4; k++ {
		o(b, k, acc(k))
	}
	b.Raw("SUB X16, X11, X11").
		Raw("JMP big").
		Label("small").
		Raw("BEQZ X11, fold").
		Raw("VSETVLI X11, E32, M1, TU, MA, X14").
		Raw("VLE32V (X10), " + va(0))
	if two {
		b.Raw("VLE32V (X12), " + vb(0))
	}
	o(b, 0, acc(0))
	b.Raw("SLLI $2, X14, X17").
		Raw("ADD X17, X10, X10")
	if two {
		b.Raw("ADD X17, X12, X12")
	}
	b.Raw("SUB X14, X11, X11").
		Raw("JMP small").
		Label("fold").
		Raw("VSETVLI X13, E32, M1, TA, MA, X14").
		Raw("VFADDVV V9, V8, V8").
		Raw("VFADDVV V11, V10, V10").
		Raw("VFADDVV V10, V8, V8").
		Raw("VFMVSF F0, V12").
		Raw("VFREDUSUMVS V12, V8, V13").
		Raw("VFMVFS V13, F0").
		StoreRet("F0", "ret").Ret()
	return b
}
