"""Arithmetic on existing source/model annotations; no semantic inference."""

VERSION = "observed-interaction-rates-v1"
SPEECH_FORMS = ("clean", "word_order", "restart", "omission", "sound_alike")


def profile_rates(profile):
    """Return missing data explicitly; correction/repair rates are not ASR rates."""
    result = {"topic_probability": None, "topic_source": "missing_profile_statistics",
              "speech_counts": None, "speech_source": "missing_speech_annotations"}
    if not isinstance(profile, dict):
        return result
    preparation = profile.get("preparation", {})
    stats = preparation.get("source_statistics")
    if stats is not None:
        if not isinstance(stats, dict):
            raise ValueError("Profile source_statistics must be an object")
        if (stats.get("version") != VERSION or stats.get("source_sha256") != profile.get("source_sha256")):
            raise ValueError("Observed statistics do not match profile source")
        topic = stats.get("topic_shift")
        if topic is not None:
            if not isinstance(topic, dict):
                raise ValueError("Profile topic-shift statistics must be an object")
            count, total = topic.get("count"), topic.get("opportunities")
            if type(count) is not int or type(total) is not int or not 0 <= count <= total or total <= 0:
                raise ValueError("Invalid profile topic-shift statistics")
            result.update(topic_probability=count / total, topic_source=topic["source"])
        counts = stats.get("speech_form_counts")
        if counts is not None:
            result.update(speech_counts=counts, speech_source=stats.get("speech_source", "profile_speech_counts"))
    counts = result["speech_counts"]
    if counts is not None:
        if (not isinstance(counts, dict) or set(counts) - set(SPEECH_FORMS)
                or any(type(n) is not int or n < 0 for n in counts.values()) or sum(counts.values()) <= 0):
            raise ValueError("Invalid profile speech-form counts")
    return result
