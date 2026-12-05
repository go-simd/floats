//go:build ppc64le

package floats

import (
	"testing"

	"golang.org/x/sys/cpu"
)

// TestBinop32BothForms runs the Add32/Sub32/Mul32 tests once down the POWER8
// (LXVW4X) kernels and, on a POWER9 CPU, once more down the LXV/STXV kernels,
// by forcing hasP9.
func TestBinop32BothForms(t *testing.T) {
	saved := hasP9
	defer func() { hasP9 = saved }()
	forms := []struct {
		name string
		p9   bool
	}{{"vsx", false}}
	if cpu.PPC64.IsPOWER9 {
		forms = append(forms, struct {
			name string
			p9   bool
		}{"vsx9", true})
	}
	for _, f := range forms {
		hasP9 = f.p9
		t.Run(f.name, func(t *testing.T) {
			t.Run("BitIdentical", TestBinop32BitIdentical)
			t.Run("Aliasing", TestBinop32Aliasing)
			t.Run("Lengths", TestBinop32Lengths)
			t.Run("GuardPages", TestBinop32GuardPages)
		})
	}
}
