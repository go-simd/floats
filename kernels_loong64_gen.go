//go:build ignore

// Command gen produces kernels_loong64.s with go-asmgen: LSX (128-bit vector)
// FMA reduction kernels for the float32 dot product, sum and
// sum-of-squared-differences. The float64 reductions have no kernel here: they
// run as four-accumulator Go loops (see kernels_loong64.go).
//
// The Go assembler (checked on Go 1.27) has the LSX vector load/store (VMOVQ),
// the scalar FP ops (MOVD/MOVF, ADDD/ADDF, SUBD/SUBF, FMADDD/FMADDF) and the LSX
// vector add/subtract/xor (VADDF = vfadd.s, VSUBF = vfsub.s, VXORV = vxor.v),
// which the kernels use by name. It does NOT yet have the LSX fused
// multiply-add (vfmadd.s; Go CL 845165 is pending), so that one is emitted as
// its fixed LoongArch encoding via WORD:
//
//	vfmadd.s vd,vj,vk,va  =  0x09100000 | va<<15 | vk<<10 | vj<<5 | vd   (vd = vj*vk + va)
//
// fma() below builds the word from the register numbers (for instance
// acc=V2 += V0*V1 is 0x09110402, the encoding the earlier single-accumulator
// kernel hard-coded, checked against GNU as at the time).
//
// Vector operand order matches the scalar one: VSUBF V1, V0, V3 → V3 = V0 - V1
// (vfsub.s $vr3,$vr0,$vr1).
//
// Four independent accumulators (V2, V4, V5, V6) take sixteen floats per trip
// of the main loop, so four FMA (or add) chains overlap instead of one. A
// 4-lane loop on V2 takes what is left down to < 4, then the accumulators are
// folded as (V2+V4)+(V5+V6), spilled to a 16-byte stack scratch with VMOVQ, the
// lanes summed in scalar FPRs and the < 4 tail finished. Lane numbering is
// irrelevant: every op is an element-wise reduction with a commutative
// horizontal sum, and reduce_bound_test.go asserts the error bound. LSX is the
// standard LA464 baseline, so there is no runtime feature gate.
//
// Scalar operand orders (verified on qemu): ADDD/SUBD/MULD `A, B, D` → D = A op
// B (so SUBD b, a → a-b); FMADDD/FMADDF `A, B, C, D` → D = A + B*C (the FIRST
// operand is the addend).
//
// Run: go run kernels_loong64_gen.go
package main

import (
	"fmt"
	"os"

	"github.com/go-asmgen/asmgen/abi"
	"github.com/go-asmgen/asmgen/emit"
	"github.com/go-asmgen/asmgen/loong64"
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
	f := emit.NewFile("loong64")
	f.Add(dotF32().Func())
	f.Add(sumF32().Func())
	f.Add(ssdF32().Func())
	if err := os.WriteFile("kernels_loong64.s", []byte(f.String()), 0o644); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Println("wrote kernels_loong64.s")
}

// Register plan: R4 a_base, R5 a_len, R6 b_base (LoadArg); R7 i; R8 byte off;
// R9 i+stride; R3 is SP (frame base for the scratch spill).
// Vectors: accumulators V2, V4, V5, V6; a strips V8..V11; b strips V12..V15;
// differences V16..V19.

var accs = [4]int{2, 4, 5, 6}

// fma returns the WORD for vfmadd.s $vr<vd>,$vr<vj>,$vr<vk>,$vr<va>.
func fma(vd, vj, vk, va int) string {
	return fmt.Sprintf("WORD $0x%08x", 0x09100000|va<<15|vk<<10|vj<<5|vd)
}

// foldF32 folds the four accumulators into V2, spills it and sums the four lanes.
func foldF32(b *loong64.Builder) {
	b.Raw("VADDF V2, V4, V2").
		Raw("VADDF V5, V6, V5").
		Raw("VADDF V2, V5, V2").
		Raw("MOVV $32, R11").Raw("ADDV R3, R11, R11").
		Raw("VMOVQ V2, (R11)").
		Raw("MOVF (R11), F0").
		Raw("MOVF 4(R11), F1").
		Raw("MOVF 8(R11), F2").
		Raw("MOVF 12(R11), F3").
		Raw("ADDF F0, F1, F0").
		Raw("ADDF F0, F2, F0").
		Raw("ADDF F0, F3, F0")
}

// zero clears the four accumulators.
func zero(b *loong64.Builder) {
	for _, a := range accs {
		b.Raw(fmt.Sprintf("VXORV V%d, V%d, V%d", a, a, a))
	}
}

// loads loads strip k (4 floats) of a (and b) into V8+k (V12+k): R10/R11 are
// the strip addresses, R8 the byte offset of the trip.
func loads(b *loong64.Builder, k int, two bool) {
	b.Raw(fmt.Sprintf("VMOVQ %d(R10), V%d", 16*k, 8+k))
	if two {
		b.Raw(fmt.Sprintf("VMOVQ %d(R11), V%d", 16*k, 12+k))
	}
}

// kernel emits the shared shape. step(k, acc) accumulates strip k into acc.
func kernel(name string, sig abi.Signature, two bool, step func(b *loong64.Builder, k, acc int), scalar func(b *loong64.Builder)) *loong64.Builder {
	b := loong64.NewFunc(name, sig, 48)
	b.LoadArg("a_base", "R4").LoadArg("a_len", "R5")
	if two {
		b.LoadArg("b_base", "R6")
	}
	zero(b)
	b.Raw("MOVV $0, R7").
		Label("bloop").
		Raw("ADDV $16, R7, R9").Raw("BLT R5, R9, vloop").
		Raw("SLLV $2, R7, R8").
		Raw("ADDV R4, R8, R10")
	if two {
		b.Raw("ADDV R6, R8, R11")
	}
	for k := 0; k < 4; k++ {
		loads(b, k, two)
	}
	for k := 0; k < 4; k++ {
		step(b, k, accs[k])
	}
	b.Raw("ADDV $16, R7, R7").Raw("JMP bloop").
		Label("vloop").
		Raw("ADDV $4, R7, R9").Raw("BLT R5, R9, vtail").
		Raw("SLLV $2, R7, R8").
		Raw("ADDV R4, R8, R10")
	if two {
		b.Raw("ADDV R6, R8, R11")
	}
	loads(b, 0, two)
	step(b, 0, accs[0])
	b.Raw("ADDV $4, R7, R7").Raw("JMP vloop").
		Label("vtail")
	foldF32(b)
	scalar(b)
	b.Label("done").StoreRet("F0", "ret").Ret()
	return b
}

func dotF32() *loong64.Builder {
	return kernel("dot32LSX", dotSig(abi.Float32), true,
		func(b *loong64.Builder, k, acc int) { b.Raw(fma(acc, 8+k, 12+k, acc)) }, // acc += a*b
		func(b *loong64.Builder) {
			b.Label("sloop").
				Raw("BGE R7, R5, done").
				Raw("SLLV $2, R7, R8").
				Raw("ADDV R4, R8, R10").Raw("MOVF (R10), F1").
				Raw("ADDV R6, R8, R11").Raw("MOVF (R11), F2").
				Raw("FMADDF F0, F1, F2, F0").
				Raw("ADDV $1, R7, R7").Raw("JMP sloop")
		})
}

func sumF32() *loong64.Builder {
	return kernel("sum32LSX", sumSig(abi.Float32), false,
		func(b *loong64.Builder, k, acc int) { b.Raw(fmt.Sprintf("VADDF V%d, V%d, V%d", acc, 8+k, acc)) }, // acc += a
		func(b *loong64.Builder) {
			b.Label("sloop").
				Raw("BGE R7, R5, done").
				Raw("SLLV $2, R7, R8").
				Raw("ADDV R4, R8, R10").Raw("MOVF (R10), F1").
				Raw("ADDF F0, F1, F0").
				Raw("ADDV $1, R7, R7").Raw("JMP sloop")
		})
}

func ssdF32() *loong64.Builder {
	return kernel("sumSqDiff32LSX", dotSig(abi.Float32), true,
		func(b *loong64.Builder, k, acc int) {
			b.Raw(fmt.Sprintf("VSUBF V%d, V%d, V%d", 12+k, 8+k, 16+k)). // d = a-b
											Raw(fma(acc, 16+k, 16+k, acc)) // acc += d*d
		},
		func(b *loong64.Builder) {
			b.Label("sloop").
				Raw("BGE R7, R5, done").
				Raw("SLLV $2, R7, R8").
				Raw("ADDV R4, R8, R10").Raw("MOVF (R10), F1").
				Raw("ADDV R6, R8, R11").Raw("MOVF (R11), F2").
				Raw("SUBF F2, F1, F1").
				Raw("FMADDF F0, F1, F1, F0").
				Raw("ADDV $1, R7, R7").Raw("JMP sloop")
		})
}
