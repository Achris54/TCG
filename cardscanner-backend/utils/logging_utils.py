import logging
import time

# Log file setup
logging.basicConfig(filename="scanner.log", level=logging.INFO)


def log_event(event_type, details):
    """
    Simple logger for debugging OCR, API, or processing issues.
    """
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    logging.info(f"{timestamp} | {event_type}: {details}")
