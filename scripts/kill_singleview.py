import os
import subprocess
import signal

def main():
    # Get all running processes
    cmd = "ps -ef | grep -E 'run_all_quality_sets.sh|litpose'"
    output = subprocess.check_output(cmd, shell=True, text=True)
    
    pids_to_kill = []
    
    for line in output.split('\n'):
        if not line.strip(): continue
        if "grep" in line: continue
        
        # Absolutely skip ANYTHING that says multiview
        if "multiview" in line.lower() or "multiview" in line:
            print(f"SAFE: Ignoring Multiview process: {line}")
            continue
            
        parts = line.split(maxsplit=7)
        if len(parts) < 8: continue
        pid = int(parts[1])
        cmdline = parts[7]
        
        # Only target run_all_quality_sets.sh or litpose train for Single View cameras
        if "run_all_quality_sets.sh" in cmdline or ("litpose train" in cmdline and "LP_Multiview" not in cmdline):
            print(f"KILLING Single-View Process: PID {pid} -> {cmdline[:60]}...")
            pids_to_kill.append(pid)

    # Safely kill them
    for pid in pids_to_kill:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    print("Single-View processes successfully terminated. Multiview was completely untouched.")

if __name__ == "__main__":
    main()
