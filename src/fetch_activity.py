"""Save public GitHub activity to data/activity.json. Needs GITHUB_TOKEN (set by GitHub Actions)."""
import json
import os
import pathlib
import urllib.request

USER = "melisa-cihan"
LEVELS = ["NONE", "FIRST_QUARTILE", "SECOND_QUARTILE", "THIRD_QUARTILE", "FOURTH_QUARTILE"]
QUERY = """query($login: String!) { user(login: $login) {
  contributionsCollection { contributionCalendar { totalContributions weeks { contributionDays { date contributionCount contributionLevel } } } }
  repositories(first: 100, ownerAffiliations: OWNER, isFork: false, privacy: PUBLIC) {
    nodes { languages(first: 20) { edges { size node { name } } } } } } }"""

request = urllib.request.Request(
    "https://api.github.com/graphql",
    data=json.dumps({"query": QUERY, "variables": {"login": USER}}).encode(),
    headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "User-Agent": "profile-readme"},
)
with urllib.request.urlopen(request, timeout=30) as response:
    answer = json.load(response)
if "errors" in answer:
    raise SystemExit(answer["errors"])
user = answer["data"]["user"]

calendar = user["contributionsCollection"]["contributionCalendar"]
languages = {}
for repo in user["repositories"]["nodes"]:
    for edge in repo["languages"]["edges"]:
        name = edge["node"]["name"]
        languages[name] = languages.get(name, 0) + edge["size"]

path = pathlib.Path(__file__).parent / "data" / "activity.json"
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps({
    "total": calendar["totalContributions"],
    "weeks": [[[d["date"], d["contributionCount"], LEVELS.index(d["contributionLevel"])] for d in week["contributionDays"]] for week in calendar["weeks"]],
    "languages": dict(sorted(languages.items(), key=lambda item: -item[1])),
}) + "\n")
print(calendar["totalContributions"], "contributions,", len(languages), "languages")
