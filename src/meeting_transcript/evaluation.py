import re
import unicodedata
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from jiwer import process_words


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text))


def reference_words(archive, meeting):
    words = []
    with ZipFile(archive) as zf:
        for speaker in "ABCD":
            with zf.open(f"words/{meeting}.{speaker}.words.xml") as stream:
                root = ET.parse(stream).getroot()
            for node in root.findall("w"):
                if node.get("punc") == "true" or not normalize(node.text or ""):
                    continue
                words.append((float(node.attrib["starttime"]), speaker, node.text))
    return [text for _, _, text in sorted(words, key=lambda item: (item[0], item[1]))]


def counts(reference, hypothesis):
    score = process_words(normalize(" ".join(reference)), normalize(" ".join(hypothesis)))
    return {"reference_words": score.hits + score.substitutions + score.deletions,
            "substitutions": score.substitutions, "deletions": score.deletions,
            "insertions": score.insertions, "correct": score.hits}


def wer(row):
    return (row["substitutions"] + row["deletions"] + row["insertions"]) / row["reference_words"]
