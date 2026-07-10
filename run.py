import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from main import main as run_service

if __name__ == "__main__":
    run_service()
