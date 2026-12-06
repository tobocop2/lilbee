#!/bin/sh
# Stop the process whose pid is $1 once stdin reaches EOF, if it still runs.
# lilbee holds the write end of the pipe on stdin until it stops the process or dies.
read -r _
kill -0 "$1" 2>/dev/null && kill "$1"
