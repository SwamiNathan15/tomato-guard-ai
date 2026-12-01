"""Short response strings for the chat API."""

SUPPORTED_LANGUAGES = {"en", "ta"}
TAMIL_REVIEW_NOTICE = "Tamil text needs native-speaker review."

# Tamil strings below are drafts and need native-speaker review.
_MESSAGES = {
    "en": {
        "guide_review_needed": (
            "A reviewed guide is not available for this diagnosis yet. "
            "Please contact a local agriculture officer."
        ),
        "symptoms_missing": (
            "The reviewed guide does not contain enough symptom details to ask safe "
            "follow-up questions. Please contact a local agriculture officer."
        ),
        "retake": "This scan is below the confidence threshold. Please retake the photo.",
        "simulation": "Follow-up chat is unavailable until a real model diagnosis is available.",
        "expert": "I am not sure. Please contact a local agriculture officer.",
    },
    "ta": {
        "guide_review_needed": (
            "இந்த நோய்க்கான சரிபார்க்கப்பட்ட வழிகாட்டி இன்னும் இல்லை. "
            "அருகிலுள்ள வேளாண்மை அலுவலரை அணுகுங்கள்."
        ),
        "symptoms_missing": (
            "சரிபார்க்கப்பட்ட அறிகுறி விவரங்கள் போதவில்லை. "
            "அருகிலுள்ள வேளாண்மை அலுவலரை அணுகுங்கள்."
        ),
        "retake": "இந்தப் படத்தின் நம்பகத்தன்மை குறைவு. படத்தை மீண்டும் எடுத்து முயற்சி செய்யுங்கள்.",
        "simulation": "உண்மையான நோய் கண்டறிதல் கிடைத்த பிறகே இந்த உரையாடலைப் பயன்படுத்தலாம்.",
        "expert": "உறுதியாகச் சொல்ல முடியவில்லை. அருகிலுள்ள வேளாண்மை அலுவலரை அணுகுங்கள்.",
    },
}


def is_supported_language(language: str) -> bool:
    """Check whether the requested chat language is supported."""
    return language in SUPPORTED_LANGUAGES


def message(key: str, language: str) -> str:
    """Return a localized fixed message."""
    return _MESSAGES[language][key]
