import gzip
import xml.etree.ElementTree as ET


def parse_uniprot_xml(path):
    sequences = {}
    count = 0

    with gzip.open(path, "rb") as f:
        context = ET.iterparse(f, events=("start", "end"))

        _, root = next(context)

        ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""

        for event, entry in context:
            if event != "end" or entry.tag != f"{ns}entry":
                continue

            accessions = entry.findall(f"{ns}accession")
            sequence = entry.findtext(f"{ns}sequence")

            if sequence:
                sequence = "".join(sequence.split())

                for accession in accessions:
                    sequences[accession.text] = sequence

            count += 1

            if count % 10000 == 0:
                print(f"Parsed: {count:,} entries")

            root.clear()

    print(f"Done: {count:,} entries")
    return sequences