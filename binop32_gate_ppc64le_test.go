//go:build ppc64le

package floats

// setBinop32Gate sets the CPU-feature gate of the float32 elementwise VSX kernels
// (hasVSX), returning the function that restores it and the previous value.
func setBinop32Gate(on bool) (restore func(), had bool) {
	saved := hasVSX
	hasVSX = on
	return func() { hasVSX = saved }, saved
}

// sqrt32Step: the emulated lane checks every 1021st bit pattern (about 4.2 million
// of them), not all 2^32.
const sqrt32Step = 1021

// runExhaustiveKernels runs the sampled check down the VSX kernel.
// It runs the POWER8 (LXVW4X) forms with hasP9 forced off and, where the CPU is
// POWER9 or later, the ISA-3.0 (LXV) forms as well.
func runExhaustiveKernels(run func(label string)) {
	saved := hasP9
	defer func() { hasP9 = saved }()
	hasP9 = false
	run("vsx")
	if saved {
		hasP9 = true
		run("vsx9")
	}
}
