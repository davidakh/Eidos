"""Checks code as parts are added."""

import os # helps python work with files and folders
import sys # helps python work with applications

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")) # helps python find the qst library

import numpy as np # helps python with math

def ok(msg): # wraps a message
    print(f"  PASS  {msg}") # prints the message with 'Pass' infront

if __name__ == "__main__": # main function
    CHECKS = {k[len("ckeck_"):]: f for k, f in list(globals().items()) if k.startswith("check_")} # allows check.py to add more checks as parts are added
    which = sys.argv[1] if len(sys.argv) > 1 else "all" # helps with file search
    if not CHECKS: # prevents crashes if checks are absent
        sys.exit("No checks yet. Each guide adds one.")
    if which != "all" and which not in CHECKS: # prevents crashes if check is misspelled or absent
        sys.exit(f"No checks called '{which}'. Checks you have so far: {', '.join(CHECKS or 'none')}")
    for name in (CHECKS if which == "all" else [which]): # checks for the available checks
        print(f"\n{name}")
        CHECKS[name]() # looks up a function to run
    print("\nAll good.") 