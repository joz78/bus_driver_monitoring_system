"""utils/logger.py"""
import logging
import os


def setup_logger(level=logging.INFO):
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join("logs", "system.log")),
        ],
    )
