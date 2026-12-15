import argparse
import csv
import json
import posixpath
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET


MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DOC_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
NS = {"main": MAIN_NS}


def read_shared_strings(archive):
    try:
        stream = archive.open("xl/sharedStrings.xml")
    except KeyError:
        return []

    strings = []
    root = None
    for event, element in ET.iterparse(stream, events=("start", "end")):
        if event == "start" and root is None:
            root = element
        elif event == "end" and element.tag == f"{{{MAIN_NS}}}si":
            strings.append(
                "".join(text.text or "" for text in element.findall(".//main:t", NS))
            )
            element.clear()
            if root is not None:
                root.clear()
    stream.close()
    return strings


def first_worksheet_path(archive):
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    targets = {
        relationship.attrib["Id"]: relationship.attrib["Target"]
        for relationship in relationships.findall(f"{{{PKG_REL_NS}}}Relationship")
    }
    sheet = workbook.find("main:sheets/main:sheet", NS)
    if sheet is None:
        raise ValueError("The workbook does not contain a worksheet.")

    relationship_id = sheet.attrib[f"{{{DOC_REL_NS}}}id"]
    target = targets[relationship_id]
    return (
        target.lstrip("/")
        if target.startswith("/")
        else posixpath.normpath(posixpath.join("xl", target))
    )


def column_index(cell_reference):
    letters = "".join(character for character in cell_reference if character.isalpha())
    index = 0
    for character in letters.upper():
        index = index * 26 + ord(character) - ord("A") + 1
    return index - 1


def cell_value(cell, shared_strings):
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        return "".join(text.text or "" for text in cell.findall(".//main:t", NS))

    value = cell.find("main:v", NS)
    if value is None or value.text is None:
        return ""
    if cell_type == "s":
        return shared_strings[int(value.text)]
    return value.text


def json_list(values):
    return json.dumps(sorted(values), ensure_ascii=False)


def read_records(workbook_path):
    with zipfile.ZipFile(workbook_path) as archive:
        shared_strings = read_shared_strings(archive)
        worksheet_path = first_worksheet_path(archive)
        with archive.open(worksheet_path) as worksheet:
            rows = ET.iterparse(worksheet, events=("end",))
            headers = None
            for _, row in rows:
                if row.tag != f"{{{MAIN_NS}}}row":
                    continue

                cells = {
                    column_index(cell.attrib["r"]): cell_value(cell, shared_strings)
                    for cell in row.findall("main:c", NS)
                }
                if headers is None:
                    headers = {
                        index: value.strip()
                        for index, value in cells.items()
                        if value.strip()
                    }
                    required = {
                        "drug1_cid",
                        "drug2_cid",
                        "interaction_label",
                        "effect",
                        "no_effect",
                        "source_interaction_id",
                        "zip_entry",
                        "section",
                    }
                    missing = sorted(required - set(headers.values()))
                    if missing:
                        raise ValueError(
                            "Missing required columns in interaction workbook: "
                            + ", ".join(missing)
                        )
                    row.clear()
                    continue

                values = {
                    headers[index]: value
                    for index, value in cells.items()
                    if index in headers
                }
                excel_row = int(row.attrib["r"])
                row.clear()
                yield excel_row, values


def canonical_pair(first_cid, second_cid, excel_row):
    first_cid = first_cid.strip()
    second_cid = second_cid.strip()
    if not first_cid or not second_cid:
        raise ValueError(f"Missing drug CID in Excel row {excel_row}.")
    return tuple(sorted((first_cid, second_cid), key=lambda cid: (int(cid), cid)))


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare(workbook_path, output_dir):
    pair_effects = {}
    pairs = {}
    evidence_count = 0

    for excel_row, record in read_records(workbook_path):
        pair = canonical_pair(
            record["drug1_cid"], record["drug2_cid"], excel_row
        )
        label = record["interaction_label"].strip()
        if not label:
            raise ValueError(f"Missing interaction_label in Excel row {excel_row}.")
        key = pair + (label,)
        effect = record["effect"].strip()
        no_effect = record["no_effect"].strip()
        if no_effect not in {"", "0", "1"}:
            raise ValueError(
                f"Unexpected no_effect value {no_effect!r} in Excel row {excel_row}."
            )
        no_effect_bucket = no_effect or "unknown"

        aggregate = pair_effects.setdefault(
            key,
            {
                "evidence_count": 0,
                "effect_values": set(),
                "no_effect_counts": defaultdict(int),
                "source_interaction_ids": set(),
                "source_documents": set(),
                "sections": set(),
                "excel_rows": [],
            },
        )
        aggregate["evidence_count"] += 1
        if effect:
            aggregate["effect_values"].add(effect)
        aggregate["no_effect_counts"][no_effect_bucket] += 1
        if record["source_interaction_id"]:
            aggregate["source_interaction_ids"].add(
                record["source_interaction_id"].strip()
            )
        if record["zip_entry"]:
            aggregate["source_documents"].add(record["zip_entry"].strip())
        if record["section"]:
            aggregate["sections"].add(record["section"].strip())
        aggregate["excel_rows"].append(excel_row)

        pair_aggregate = pairs.setdefault(
            pair,
            {
                "evidence_count": 0,
                "interaction_labels": set(),
                "effect_values": set(),
                "no_effect_counts": defaultdict(int),
                "excel_rows": [],
            },
        )
        pair_aggregate["evidence_count"] += 1
        pair_aggregate["interaction_labels"].add(label)
        if effect:
            pair_aggregate["effect_values"].add(effect)
        pair_aggregate["no_effect_counts"][no_effect_bucket] += 1
        pair_aggregate["excel_rows"].append(excel_row)
        evidence_count += 1

    if evidence_count == 0:
        raise ValueError(f"No interaction records found in {workbook_path}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    pair_effect_rows = []
    for (first_cid, second_cid, label), aggregate in sorted(pair_effects.items()):
        counts = aggregate["no_effect_counts"]
        pair_effect_rows.append(
            {
                "pair_cid_1": first_cid,
                "pair_cid_2": second_cid,
                "interaction_label": label,
                "evidence_count": aggregate["evidence_count"],
                "effect_values": json_list(aggregate["effect_values"]),
                "no_effect_0_rows": counts["0"],
                "no_effect_1_rows": counts["1"],
                "no_effect_unknown_rows": counts["unknown"],
                "mixed_no_effect_flags": counts["0"] > 0 and counts["1"] > 0,
                "source_interaction_ids": json_list(
                    aggregate["source_interaction_ids"]
                ),
                "source_documents": json_list(aggregate["source_documents"]),
                "sections": json_list(aggregate["sections"]),
                "excel_row_numbers": json.dumps(aggregate["excel_rows"]),
            }
        )

    pair_rows = []
    for (first_cid, second_cid), aggregate in sorted(pairs.items()):
        counts = aggregate["no_effect_counts"]
        pair_rows.append(
            {
                "pair_cid_1": first_cid,
                "pair_cid_2": second_cid,
                "evidence_count": aggregate["evidence_count"],
                "interaction_labels": json_list(aggregate["interaction_labels"]),
                "effect_values": json_list(aggregate["effect_values"]),
                "no_effect_0_rows": counts["0"],
                "no_effect_1_rows": counts["1"],
                "no_effect_unknown_rows": counts["unknown"],
                "mixed_no_effect_flags": counts["0"] > 0 and counts["1"] > 0,
                "excel_row_numbers": json.dumps(aggregate["excel_rows"]),
            }
        )

    write_csv(
        output_dir / "pair_effects.csv",
        [
            "pair_cid_1",
            "pair_cid_2",
            "interaction_label",
            "evidence_count",
            "effect_values",
            "no_effect_0_rows",
            "no_effect_1_rows",
            "no_effect_unknown_rows",
            "mixed_no_effect_flags",
            "source_interaction_ids",
            "source_documents",
            "sections",
            "excel_row_numbers",
        ],
        pair_effect_rows,
    )
    write_csv(
        output_dir / "pair_summary.csv",
        [
            "pair_cid_1",
            "pair_cid_2",
            "evidence_count",
            "interaction_labels",
            "effect_values",
            "no_effect_0_rows",
            "no_effect_1_rows",
            "no_effect_unknown_rows",
            "mixed_no_effect_flags",
            "excel_row_numbers",
        ],
        pair_rows,
    )
    return evidence_count, len(pairs), len(pair_effects)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate DDI evidence by unordered drug pair and interaction label. "
            "Source-row numbers refer to rows in the original Excel workbook."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("edges_reduced 1.xlsx"),
        help="Interaction workbook (default: edges_reduced 1.xlsx)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("prepared_data"),
        help="Directory for CSV outputs (default: prepared_data)",
    )
    args = parser.parse_args()
    evidence, pair_count, pair_effect_count = prepare(args.input, args.output_dir)
    print(f"Evidence rows aggregated: {evidence}")
    print(f"Unique unordered drug pairs: {pair_count}")
    print(f"Unique pair/interaction-label rows: {pair_effect_count}")
    print(f"Outputs written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
