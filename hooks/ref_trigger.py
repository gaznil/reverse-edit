"""Claude Code UserPromptSubmit hook: when a message brings a reference video, remind the agent to measure it first.

Register in settings.json (hooks -> UserPromptSubmit -> command: python <path>/hooks/ref_trigger.py).
Reads the hook JSON on stdin, prints nothing unless the prompt has a video file / video link AND a reference-ish word,
or a video file plus any video-making word. Never blocks the prompt.
"""
import json, re, sys

VIDEO = re.compile(r"(\.(mp4|mov|m4v|webm|mkv)\b)|instagram\.com/(reel|p)/|youtu\.be/|youtube\.com/(watch|shorts)|tiktok\.com/",
                   re.I)
WORDS = re.compile(r"\b(ref|refs|reference|like this|this style|copy|inspire|match|break (it|this) down|reverse|"
                   r"prompt guy|reel|edit|preset|style)\b", re.I)


def main():
    try:
        data = json.load(sys.stdin)
    except Exception:
        return
    p = data.get("prompt") or ""
    if VIDEO.search(p) and WORDS.search(p):
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext":
              "A reference video is in this message: use the reverse-edit skill FIRST - run breakdown.py on it (and "
              "element.py on its hero moves) before writing any prompt, plan or edit; prove the render after."}}))


if __name__ == "__main__":
    main()
