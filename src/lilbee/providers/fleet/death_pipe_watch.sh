#!/bin/sh
# Stop the process whose pid is $1 once stdin reaches EOF, if it still runs.
# lilbee holds the write end of the pipe on stdin. A line means that lilbee stopped
# the process itself; EOF without a line means that lilbee died.
read -r _ && exit 0
kill -0 "$1" 2>/dev/null && kill "$1"
