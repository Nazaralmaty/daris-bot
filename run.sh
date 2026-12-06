#!/bin/zsh
# launchd on the mini starts this through ssh localhost (TCC blocks launchd agents from /Volumes/SSD)
cd "${0:A:h}" || exit 1
mkdir -p data
exec .venv/bin/python bot.py
