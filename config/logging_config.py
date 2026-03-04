import logging
import logging.config
from pathlib import Path

LOG_DIR = Path('logs')

def setup_logging(log_level: str = 'INFO')->None:
    LOG_DIR.mkdir(exist_ok=True)

    config = {
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            'detailed': {
                'format': '%(asctime)s | %(levelname) - 8s | %(name)s:%(lineno)d | %(message)s',
                'datefmt': '%Y-%m-%d %H:%M:%S',
            },
            'simple': {
                'format': '%(asctime)s | %(levelname)s: %(message)s',
            },
        },
        'handlers': {
            'console': {
                'class': 'logging.StreamHandler',
                'formatter': 'simple',
                'level': "INFO",
            },
            'file': {
                'class': 'logging.handlers.RotatingFileHandler',
                'filename': LOG_DIR / 'app.log',
                'maxBytes': 1024 * 1024 * 10,
                'backupCount': 5,
                'formatter': 'detailed',
                'level': 'DEBUG',
                'encoding': 'utf-8',
            },
        },
        'root': {
            'level': 'DEBUG',
            'handlers': ['console', 'file'],
                },
        }

    logging.config.dictConfig(config)