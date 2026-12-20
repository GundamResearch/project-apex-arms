"""BD. Run BC on HadCM3L-C including one-age and spatial sensitivities."""
import bridge
DRIVERS=('seasonal','without_57_6','small_window')
if __name__=='__main__':
    for d in DRIVERS:
        bridge.select(d)
        print(d,flush=True)
        bridge.run()