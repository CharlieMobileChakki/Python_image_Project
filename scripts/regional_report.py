"""Offline audit of the 20-case live run. Run with python -m scripts.regional_report."""

import csv
import json
from collections import Counter
from html import escape as h
from pathlib import Path

ROOT = Path("test_output/regional20")
# Visual observations of this run only. Never used for inference.
NOTES = """Punjabi Patiala|F|Kameez, pleated salwar, phulkari dupatta, earrings|Salwar detected without Patiala specificity. Embroidery and neckline reconstructed under the sheer layer. Separate earrings failed cutout.|Compare visible motifs only and request a closer earring reference.
Punjabi kurta pajama|M|Kurta, pajama, waistcoat, turban|Turban absent from inventory and pajama called salwar. Initial full and single reference was female. Separate male attempt blocked by throttling.|Inventory headwear separately and check lower-leg construction.
Tamil silk saree|F|Kanjeevaram saree, short-sleeved blouse|Saree included a second blouse and separate blouse lost sleeves. Recheck removed attached sleeves. Silk weave origin remains unverified.|Preserve the original sleeve crop and validate each piece independently.
Kerala kasavu|M|Shirt, bordered mundu, angavastram|Shirt called kurta and shoulder cloth called dupatta. First full run used a female portrait and dropped the shoulder cloth. Raw review missed this.|Pass the lower-garment role and compare the selected indices with every required input.
Bihari kurta dhoti|M|Kurta, dhoti, checked gamcha|Gamcha called dupatta. First run used a female reference. Dhoti dropped in planning. Fitted pale lower garment replaces the original folds.|Resolve wrapped lower garments before curation. Preserve check scale.
Rajputi poshak|F|Short upper layer, ghagra, bandhej odhni, head ornament|Upper piece lengthened. Sheer odhni rendered with an inner silhouette. Jewellery cutout incomplete. Hidden underlayers unknown.|Use regional layer boundaries and a separate close-up for ornaments.
Gujarati kediyu|M|Flared kediyu, dhoti, visible turban|Flared top labeled kurta. Turban missing. Red dhoti analyzed as drape. Embroidery layout approximate.|Compare gathered waist and garment openings. Route headwear separately.
Bengali saree|F|White red-bordered saree, red blouse, bangles|Two clothing items, but original regional drape uncertain and blouse neckline altered. Bangles untested.|Review pallu direction and neckline against uncropped detail.
Maharashtrian Nauvari|F|Single tucked saree, green blouse, ornaments|Inventory invented dhoti pants from continuous folds. Removed manually before rendering. Saree included blouse. Recheck removed blouse but lost leg tuck. Initial try-on omitted the purple saree. Jewellery untested.|Audit continuity from waist to between-leg folds before splitting.
Kashmiri pheran|M|Dark pheran, pale trousers, cap|Pheran classified as long kurta. Cap missing. Only the lower part of trousers is visible.|Flag hidden waistband and upper construction. Preserve regional cut.
Kashmiri embroidered pheran|F|Embroidered pheran, trousers, patterned headscarf|Pheran called kurta and headscarf called dupatta. Scarf scale differs. Lower garment partly hidden.|Distinguish head covering from shoulder drape and retain border widths.
Assamese ensemble|F|Mekhela, chador, blouse|Mekhela and chador collapsed into one saree. Generated source itself resembles a saree. Separate boundary uncertain. Try-on changed red blouse to cream.|Verify with a local reviewer and a second angle before assigning two pieces.
Manipuri ensemble|F|Phanek, blouse, sheer innaphi|Striped lower wrap rendered together with sheer layer. Sheer layer duplicated separately with a visible form. Try-on lost the stripes.|Mask transparent layers independently and flag unresolved silhouettes.
Bridal lehenga|F|Choli, lehenga, veil, necklace, earrings, bangles, headpiece|Three visible layers fused into one dress. Jewellery output retained the wearer. New local guard rejects that saved sample. Wrist placement failed.|Require separate crops for jewellery and separate boundaries across the visible midriff.
Sherwani|M|Sherwani, churidar, stole|Inventory named one coat twice as kurta and sherwani. Duplicate manually excluded before generation. Stole labeled dupatta.|Compare overlapping boxes, fasteners and embroidery before generating independent layers.
Modest layered look|F|Abaya, hijab, camel coat|Hijab recognized but routed as an upper garment. Black inner dress rendered sleeveless despite occlusion.|Protect unknown sleeve coverage and use dedicated headwear placement.
Winter layers|M|Puffer, cable sweater, jeans|All three extracted. Wash lighter and outer jacket closed over a previously open front.|Preserve closure state and measure denim on a matching visible patch.
Contemporary fusion|F|Asymmetric floral tunic, cropped denim jacket, wide trousers|Three pieces found. Tunic armholes inferred and jacket closed. Uneven hem retained but trousers omitted in the look.|Flag hidden armholes and preserve the open front.
Sportswear|F|Track jacket, white tee, track pants|White tee omitted. Track jacket zipped shut, hiding the original inner layer. Try-on retained the portrait?s patterned top.|Recheck openings for narrow visible inner layers before rendering.
Formal suit|M|Suit jacket, waistcoat, shirt, striped tie, trousers|Shirt and tie absent. Inventory audit returned HTTP 429. Three suit pieces extracted. Try-on showed the portrait?s puffer instead of the waistcoat.|Resume only missing audit after backoff and verify shirt collar and tie before generation.""".splitlines()


def load(path, default=None):
    return json.loads(path.read_text("utf8")) if path.exists() else default


def lines(path):
    return (
        [json.loads(x) for x in path.read_text("utf8").splitlines()]
        if path.exists()
        else []
    )


def photo(path, caption):
    if not path.exists():
        return ""
    url = h(path.relative_to(ROOT).as_posix())
    return f'<figure><a href="{url}"><img loading="lazy" src="{url}" alt="{h(caption)}"></a><figcaption>{h(caption)}</figcaption></figure>'


def case(n, note):
    key = f"{n:02}"
    d = ROOT / key
    title, sex, expected, observed, fix = note.split("|")
    calls = lines(d / "calls.jsonl")
    runs = lines(d / "runs.jsonl")
    jobs = {x["id"]: x for x in calls if x.get("id")}
    usd = sum(x.get("estimated_cost_usd") or 0 for x in calls)
    credits = sum(
        x.get("credits") or 0 for x in jobs.values() if not x.get("credits_refunded")
    )
    seconds = round(sum(x["seconds"] for x in runs), 1)
    posts = sum(x["method"] == "POST" for x in calls)
    throttled = sum(x.get("http") == 429 for x in calls)
    source = ROOT / "sources" / f"{n}.png"
    items = load(d / "cloth.json", [])
    labels = [x["recognized_label"] for x in items]
    rows = []
    visuals = []
    issues = []
    for i, x in enumerate(items):
        m = x["validation_metrics"]
        label = x["recognized_label"]
        visuals.append(photo(d / x["image"], label))
        problems = " · ".join(m.get("errors") or [])
        if m.get("quality_tier") == "rejected":
            issues.append(label)
        rows.append(
            f"<tr><td>{h(label)}</td><td>{h(x['category'])}</td><td>{m.get('quality_tier')}</td><td>{m.get('delta_e', '—')}</td><td>{h(problems or 'No issue returned')}</td></tr>"
        )
    visuals.insert(0, photo(d / "portrait.jpg", "Original user"))
    visuals.append(
        photo(d / "full-candidate.png", "Full candidate ? see decision below")
    )
    extra = "".join(photo(p, "Isolation recheck") for p in d.glob("check*.png"))
    extra += "".join(
        photo(p, "Rejected jewellery evidence") for p in d.glob("jewel*.png")
    )
    trials = []
    results = {}
    for stage in ["full", "single", "male", "recheck"]:
        attempts = [x for x in runs if x["stage"] == stage]
        if not attempts and not (d / f"{stage}-Outfit.json").exists():
            continue
        review = load(d / f"{stage}-Image.json", {})
        plan = load(d / f"{stage}-Outfit.json", {})
        pose = plan.get("pose", {})
        chosen = plan.get("outfit", {}).get("items", [])
        selected = [x["garment_index"] for x in chosen]
        requested = [0] if stage in ("male", "single") else list(range(len(items)))
        omitted = [labels[i] for i in requested if i not in selected] if chosen else []
        g = review.get("garments", {})
        face = review.get("face", "unverified")
        state = g.get("status", "not evaluated")
        accepted = (
            (d / f"{stage}.json").exists()
            and face == "accepted"
            and state == "accepted"
        )
        outcome = (
            "Accepted by pipeline"
            if accepted
            else ("Rejected" if review else "No reviewed output")
        )
        user = d / (
            stage + "-portrait.jpg" if stage in ("male", "recheck") else "portrait.jpg"
        )
        posefile = d / f"{stage}-pose.png"
        candidate = d / f"{stage}-candidate.png"
        body = (
            photo(user, "User reference")
            + photo(posefile, "Admin pose")
            + photo(candidate, outcome)
        )
        desc = " · ".join(g.get("issues", []))
        if omitted:
            desc += " | Omitted before render: " + ", ".join(omitted)
        if not review and attempts:
            desc += " " + str(attempts[-1]["error"])
        pose_text = pose.get("direction", "Unconfirmed")
        results[stage] = {
            "outcome": outcome,
            "face": face,
            "garments": state,
            "checks": g.get("checks"),
            "pose": pose_text,
            "selected": selected,
            "omitted": omitted,
            "issues": desc,
            "observed_pose": g.get("observed_pose"),
            "reference": str(user.relative_to(ROOT)),
            "candidate": str(candidate.relative_to(ROOT))
            if candidate.exists()
            else None,
        }
        trials.append(f"""<section><h3>{stage.upper()} &nbsp; / &nbsp; {outcome}</h3><div class="photos">{body}</div>
        <p><b>Face</b> {face} &nbsp; <b>Outfit</b> {state} &nbsp; <b>Layering</b> {(g.get("checks") or {}).get("layering", "unverified")}</p>
        <p>{h(desc)}</p><details><summary>Pose and checks</summary><p>{h(pose_text)}</p><p>Observed pose — {h(g.get("observed_pose", "Unreported"))}</p>
        <p>{h(str(g.get("checks", {})))}</p></details></section>""")
    full = results.get("full", {})
    failed = bool(
        issues
        or full.get("omitted")
        or full.get("outcome") == "Rejected"
        or (d / "guard.txt").exists()
    )
    status = "FAIL" if failed else "NEEDS REVIEW"
    reasons = []
    if issues:
        reasons.append(f"{len(issues)} extraction rejection(s)")
    if full.get("omitted"):
        reasons.append("selection incomplete")
    if full.get("outcome") != "Accepted by pipeline":
        reasons.append(full.get("garments", "no full run"))
    if (d / "guard.txt").exists():
        reasons.append((d / "guard.txt").read_text())
    for attempt in runs:
        if attempt["stage"] == "jewelry" and attempt["error"]:
            reasons.append(attempt["error"])
    reason = " · ".join(reasons) or "Regional and identity sign-off pending"
    row = {
        "source": str(source.relative_to(ROOT)),
        "extracts": [x["image"] for x in items],
        "validation": [x["validation_metrics"] for x in items],
        "runs": runs,
        "id": key,
        "gender": sex,
        "outfit": title,
        "status": status,
        "expected": expected,
        "extracted": " | ".join(labels),
        "categories": " | ".join(x["category"] for x in items),
        "review": observed,
        "reason": reason,
        "fix": fix,
        "full_face": full.get("face"),
        "full_garments": full.get("garments"),
        "full_pose": full.get("pose"),
        "seconds": seconds,
        "posts": posts,
        "http": len(calls),
        "rate_limited": throttled,
        "flux_jobs": len(jobs),
        "credits": credits,
        "vision_usd": round(usd, 7),
        "rejected_pieces": len(issues),
        "pieces": len(items),
        "trials": results,
    }
    html = f"""<article data-state="{status}"><header><h2>{key} &nbsp; {h(title)} / {sex}</h2><strong>{status}</strong></header>
    <p><b>Expected</b> {h(expected)}</p><div class="photos">{photo(source, "Generated source")}{"".join(visuals)}{extra}</div>
    <p><b>Visual review</b> {h(observed)}</p><p><b>Action</b> {h(fix)}</p>
    <p><b>Decision</b> {h(reason)}</p>
    <details><summary>Extraction scores and error messages</summary><table><tr><th>Product</th><th>Category</th><th>Tier</th><th>ΔE</th><th>Validation</th></tr>{"".join(rows)}</table></details>
    <div class="trials">{"".join(trials)}</div>
    <footer>{seconds}s · {posts} POSTs · {len(calls)} HTTP requests · {throttled} throttled · {credits} Flux credits · ${usd:.4f} Vision estimate
    &nbsp; <a href="{key}/runs.jsonl">Run log</a> · <a href="{key}/calls.jsonl">Call log</a> · <a href="{key}/cloth.json">Extraction data</a></footer></article>"""
    return row, html


def main():
    rows, cards = zip(*(case(n, note) for n, note in enumerate(NOTES, 1)))
    full = [r["trials"].get("full", {}) for r in rows]
    count = lambda field: sum(x[field] for x in rows)
    face = Counter(x.get("face", "pending") for x in full)
    outcomes = Counter(x.get("garments", "pending") for x in full)
    accepted = sum(x.get("outcome") == "Accepted by pipeline" for x in full)
    omissions = sum(bool(x.get("omitted")) for x in full)
    decisions = Counter(x["status"] for x in rows)
    summary = dict(
        cases=len(rows),
        decisions=decisions,
        face=face,
        outfit=outcomes,
        accepted_full=accepted,
        incomplete_plans=omissions,
        **{
            k: count(k)
            for k in (
                "pieces",
                "rejected_pieces",
                "posts",
                "http",
                "flux_jobs",
                "credits",
                "vision_usd",
                "rate_limited",
                "seconds",
            )
        },
    )
    summary["seconds"] = round(summary["seconds"], 1)
    print(json.dumps(summary, indent=2))
    (ROOT / "report.json").write_text(
        json.dumps({"summary": summary, "cases": rows}, indent=2), "utf8"
    )
    with (ROOT / "report.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, trials=json.dumps(row["trials"])))
    css = """
    *{box-sizing:border-box}body{background:#f4f2ed;color:#1b312d;font:16px/1.5 'Segoe UI',sans-serif;margin:auto;padding:32px 4%;max-width:1550px}
    h1{font:normal clamp(34px,5vw,68px)/1.1 Georgia;margin:10px 0}h2{font:normal 26px Georgia;margin:0}h3,footer,small,figcaption{font-size:13px}
    header,nav,.photos,.trials,.stats{display:flex;flex-wrap:wrap;gap:14px;align-items:start}header{justify-content:space-between}
    .stats div,article,aside{background:white;border:1px solid #d9ded7;padding:22px;border-radius:12px;margin:12px 0}
    .stats div{flex:1 1 130px;padding:14px}.stats b{font:32px Georgia;display:block}
    figure{margin:0;flex:1 1 115px;max-width:255px}img{width:100%;height:245px;object-fit:contain;background:#faf9f7}
    figcaption{color:#46605b}strong{color:#9c311e;background:#ffede6;padding:6px 12px;border-radius:6px}
    article[data-state="NEEDS REVIEW"] strong{background:#fcf1cc;color:#795519}
    section{flex:1 1 470px;min-width:0}section img{height:285px}footer,details{border-top:1px solid #d9ded7;padding-top:12px;margin-top:14px}
    summary{cursor:pointer;color:#126557}details{overflow:auto}table{width:100%;text-align:left;font-size:14px}td,th{padding:9px;border-bottom:1px solid #ddd}
    a{color:#116154}nav{align-items:center;position:sticky;top:0;background:#f4f2ed;padding:12px 0}input,select{font:inherit;padding:9px;border:1px solid #b2c5ba;border-radius:5px}
    @media print{nav{display:none}article{break-before:page}img,section img{height:175px}}
    """
    js = """
    function filter(){
      const q=document.querySelector('input').value.toLowerCase(), s=document.querySelector('select').value;
      document.querySelectorAll('article').forEach(a=>a.hidden=!!((s&&a.dataset.state!==s)||!a.textContent.toLowerCase().includes(q)));
    }
    document.querySelector('input').oninput=filter; document.querySelector('select').onchange=filter;
    """
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>ArangTik • Regional wardrobe audit</title><style>{css}</style>
    <small>ARANGTIK &nbsp; / &nbsp; LIVE PIPELINE AUDIT &nbsp; / &nbsp; 16 DEC 2026</small>
    <h1>From source to try-on</h1>
    <p>20 generated outfits · 4 project portraits · 1 full-look request per case plus selected component tests and rechecks. Open any image at original resolution.</p>
    <div class="stats"><div><b>{count("pieces")}</b>primary extracts</div><div><b>{count("rejected_pieces")}</b>extract flags (rejected)</div>
    <div><b>{accepted}/20</b>full looks accepted by app</div><div><b>{decisions["FAIL"]}</b>failed audits</div>
    <div><b>{decisions["NEEDS REVIEW"]}</b>need review</div><div><b>{count("credits")}</b>Flux credits</div><div><b>${count("vision_usd"):.3f}</b>Vision estimate</div></div>
    <aside><h2>Release decision · Hold</h2>
    <p>In {omissions} full runs the selected references omitted at least one extracted input. The validator sees only the selected set. Compare the planned indices to the required inventory before paying for a render. Allow explicit alternatives only when requested.</p>
    <p>Full-look face decisions — {h(str(dict(face)))}. Outfit decisions — {h(str(dict(outcomes)))}. Face rejection skips outfit review. All rejected candidates are diagnostic evidence only. A positive vision decision cannot certify identity. No independent identity sign-off was assumed. Cross-check the original portrait at full resolution.</p>
    <p>Fixes checked on live evidence — standalone sarees 03 and 09 lost the extra blouse, but 09 still lost its regional tuck. Lower-wrap role correction restored all three inputs in 04, whose recheck failed pose review. The face guard blocked the original jewellery leak in 14 on local replay.</p>
    <details open><summary>Scope, cost and interpretation</summary>
    <p>Used live upload recognition, inventory and Studio's per-item renderer directly to test separate pieces, bypassing default outfit grouping. All extracted pieces, including low-scoring ones, were supplied to the existing try-on planner for diagnosis. Portrait validation ran before try-on. These are service-level runs, with no public API or browser upload test. AI pose plans, fallback directions and project mannequin poses are distinguished in the records.</p>
    <p>Source labels indicate intended looks. Authenticity, hidden construction, body fit outside the portrait, exact weave and fibre are unconfirmed. Visual notes are thumbnail comparisons. ΔE compares the pipeline's masks and can be distorted by overlapping colours or white cloth. Texture has no independent numeric test. A rejected piece, dropped input, confirmed visual discrepancy or failed look blocks a pass. Other cases need human review.</p>
    <p>Regression suite with cloth fidelity enabled ? 352 passed, 3 failed due to missing original jewellery photos and Test Lab input fixtures. Live results above are separate from these tests. Priority fixes are inventory continuity, required-piece coverage and pose review calibration. Compare pose landmarks before accepting contradictory left/right findings. Keep face rejection enabled.</p>
    <p>Manual exclusions before rendering — 09 false pants and 15 duplicate kurta. Original inventories are in each case folder. Cases 02, 04 and 05 initially used female references due to punctuation in the selection rule. Corrected before later runs. The available portraits largely show head and shoulders. No dedicated side-profile or full-body build comparison was possible. One source per case limits pose, gender and build coverage. The generated scenes do not establish universal support.</p>
    <p>{count("posts")} POST attempts across both providers, {count("http")} HTTP requests including polling and downloads, {count("rate_limited")} HTTP 429 responses. {count("flux_jobs")} unique Flux jobs counted once by ID, refunds excluded. Vision USD uses the project token rates for known usage only. No cash conversion for credits. Excludes 20 built-in source generations, access probes and a rate-limit diagnostic. Times sum recorded stages, including failed attempts, excluding source generation. Parallel stages overlap.</p>
    </details></aside>
    <nav><input type="search" placeholder="Search cases or findings" aria-label="Search"><select aria-label="Status"><option value="">All outcomes</option><option>FAIL</option><option>NEEDS REVIEW</option></select><a href="report.csv">CSV</a><a href="report.json">JSON</a></nav>
    {"".join(cards)}<script>{js}</script></html>"""
    (ROOT / "index.html").write_text(page, "utf8")


if __name__ == "__main__":
    main()
