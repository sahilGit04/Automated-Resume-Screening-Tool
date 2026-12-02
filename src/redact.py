import re

def redact_text(text: str) -> str:
    if not text:
        return ""

    # Redact email addresses
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[REDACTED_EMAIL]', text)

    # Redact phone numbers (various formats: +1-xxx-xxx-xxxx, (xxx) xxx-xxxx, numbers with 10-15 digits)
    text = re.sub(r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', '[REDACTED_PHONE]', text)

    # Redact URLs / links (http://, https://, www., linkedin.com, github.com, etc.)
    text = re.sub(r'https?://[^\s]+|www\.[^\s]+|[a-zA-Z0-9.-]+\.(com|org|net|edu|gov|io|me|co)\b[^\s]*', '[REDACTED_LINK]', text)

    # Redact common postal address indicators or street numbers if needed, but emails, phones, and links cover primary PII.
    # Also redact typical name patterns if placed at the very beginning or identified, but standard anonymization covers emails, phones, links.
    # Let's add basic address/location pattern cleanup if needed or keep it robust.
    return text
