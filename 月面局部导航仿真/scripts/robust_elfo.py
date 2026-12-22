"""Additional joint search restricted to RAANs whose four 56-day probes retain 65 km."""
import sys
from optimize_elfo import search
from validate_elfo import trials
if __name__=='__main__':
    for arg in sys.argv[1:]:
        search(float(arg),True)
        trials(float(arg),True)
