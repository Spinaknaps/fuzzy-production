py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --gui
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m pytest -v