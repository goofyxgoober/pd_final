"""Abuse limits for public job submission."""
import re

from patchdiff import config
from patchdiff.jobs import queue


class Rejected(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


def validate_appid(raw):
    s = str(raw or "").strip()
    if not re.fullmatch(r"\d{1,9}", s) or int(s) == 0:
        raise Rejected(400, "appid must be a positive integer Steam app id")
    return str(int(s))


def check_submission(conn, ip):
    if queue.queue_depth(conn) >= config.MAX_QUEUE_DEPTH:
        raise Rejected(503, "The queue is full right now. Try again in a few minutes.")
    if ip and queue.recent_submissions(conn, ip) >= config.MAX_JOBS_PER_IP_PER_HOUR:
        raise Rejected(429, "Too many submissions from your address. Try again later.")
