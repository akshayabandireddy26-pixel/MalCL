import hashlib
import io
import os
import zipfile
from pathlib import PurePosixPath

import pefile
from pypdf import PdfReader

MAX_FILE_SIZE = 25 * 1024 * 1024
MAX_ARCHIVE_ENTRIES = 500
MAX_UNCOMPRESSED_SIZE = 100 * 1024 * 1024
EICAR_TEST_PATTERN = (
    b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$"
    b"EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
)

EXECUTABLE_EXTENSIONS = {".exe", ".dll", ".sys"}
DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".pptx", ".docm", ".xlsm", ".pptm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
SCRIPT_EXTENSIONS = {".js", ".vbs", ".bat", ".cmd", ".ps1", ".py"}
ARCHIVE_EXTENSIONS = {".zip"}

SUSPICIOUS_EXTENSIONS = EXECUTABLE_EXTENSIONS | SCRIPT_EXTENSIONS


def add_finding(findings, severity, title, detail):
    findings.append({
        "severity": severity,
        "title": title,
        "detail": detail
    })


def identify_type(data, filename):
    ext = os.path.splitext(filename.lower())[1]

    if data.startswith(b"MZ"):
        return "PE executable", ext in EXECUTABLE_EXTENSIONS

    if data.startswith(b"%PDF-"):
        return "PDF document", ext == ".pdf"

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG image", ext in IMAGE_EXTENSIONS

    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG image", ext in IMAGE_EXTENSIONS

    if data.startswith((b"GIF87a", b"GIF89a")):
        return "GIF image", ext in IMAGE_EXTENSIONS

    if data.startswith(b"BM"):
        return "BMP image", ext in IMAGE_EXTENSIONS

    if data.startswith(b"PK\x03\x04"):
        return "ZIP-based file", ext in DOCUMENT_EXTENSIONS | ARCHIVE_EXTENSIONS

    if data.startswith(b"Rar!\x1a\x07"):
        return "RAR archive", ext == ".rar"

    if data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return "OLE compound document", ext in {".doc", ".xls", ".ppt"}

    return "Unknown / unrecognised", False


def inspect_pe(data, findings):
    try:
        pe = pefile.PE(data=data, fast_load=True)
        pe.parse_data_directories()

        sections = []
        for section in pe.sections:
            name = section.Name.rstrip(b"\x00").decode(
                "ascii", errors="replace"
            )
            sections.append(name)

        imports = []
        for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", []):
            imports.append(entry.dll.decode("ascii", errors="replace"))

        if not sections:
            add_finding(findings, "medium", "No PE sections",
                        "The executable has no readable PE sections.")

        if any(section.lower() in {".upx0", ".upx1", "upx0", "upx1"}
               for section in sections):
            add_finding(findings, "low", "UPX-like section names",
                        "Section names associated with UPX packing were found.")

        suspicious_imports = {
            "virtualalloc", "writeprocessmemory",
            "createremotethread", "winexec", "shellexecutea",
            "shellexecutew", "urlmon.dll"
        }

        import_names = []
        for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", []):
            for item in entry.imports:
                if item.name:
                    import_names.append(
                        item.name.decode("ascii", errors="replace").lower()
                    )

        matches = sorted(set(import_names) & suspicious_imports)
        if matches:
            add_finding(
                findings, "medium", "Potentially sensitive API imports",
                ", ".join(matches)
            )

        return {
            "machine": hex(pe.FILE_HEADER.Machine),
            "sections": sections,
            "imported_libraries": imports,
            "entry_point": hex(pe.OPTIONAL_HEADER.AddressOfEntryPoint)
        }

    except Exception as exc:
        add_finding(findings, "medium", "PE parsing issue", str(exc))
        return {}


def inspect_pdf(data, findings):
    result = {}

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        result["pages"] = len(reader.pages)
        result["encrypted"] = reader.is_encrypted

        if reader.is_encrypted:
            add_finding(findings, "low", "Encrypted PDF",
                        "The PDF is encrypted and could not be fully inspected.")
            return result

        root = reader.trailer.get("/Root", {})
        root = root.get_object() if hasattr(root, "get_object") else root

        for key in ("/OpenAction", "/AA"):
            if key in root:
                add_finding(findings, "medium",
                            "Automatic PDF action present",
                            f"The PDF catalog contains {key}.")

        names = root.get("/Names", {})
        if hasattr(names, "get_object"):
            names = names.get_object()

        if isinstance(names, dict) and "/JavaScript" in names:
            add_finding(findings, "high", "PDF JavaScript present",
                        "The PDF contains a JavaScript name tree.")

        if isinstance(names, dict) and "/EmbeddedFiles" in names:
            add_finding(findings, "medium", "Embedded PDF files",
                        "The PDF contains an embedded-files name tree.")

        uri_count = 0
        for page in reader.pages:
            annotations = page.get("/Annots", [])
            for annotation in annotations:
                obj = annotation.get_object()
                action = obj.get("/A", {})
                if hasattr(action, "get_object"):
                    action = action.get_object()
                if isinstance(action, dict) and action.get("/URI"):
                    uri_count += 1

        result["external_links"] = uri_count
        if uri_count:
            add_finding(findings, "low", "External links found",
                        f"{uri_count} URI link annotation(s) found.")

    except Exception as exc:
        add_finding(findings, "medium", "PDF parsing issue", str(exc))

    return result


def inspect_zip(data, findings):
    result = {
        "entries": 0,
        "total_uncompressed_bytes": 0,
        "suspicious_entries": [],
        "nested_archives": []
    }

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            result["entries"] = len(infos)

            if len(infos) > MAX_ARCHIVE_ENTRIES:
                add_finding(findings, "high", "Archive entry limit exceeded",
                            "Archive contains too many entries to inspect safely.")
                return result

            total = sum(item.file_size for item in infos)
            result["total_uncompressed_bytes"] = total

            if total > MAX_UNCOMPRESSED_SIZE:
                add_finding(findings, "high", "Archive expansion limit exceeded",
                            "Declared uncompressed size exceeds the inspection limit.")
                return result

            for item in infos:
                name = item.filename
                path = PurePosixPath(name.replace("\\", "/"))

                if path.is_absolute() or ".." in path.parts:
                    add_finding(findings, "high", "Unsafe archive path",
                                "An archive entry contains an absolute or traversal path.")

                if item.flag_bits & 0x1:
                    add_finding(findings, "low", "Encrypted archive entry",
                                "At least one entry is encrypted.")

                ext = os.path.splitext(name.lower())[1]

                if ext in SUSPICIOUS_EXTENSIONS:
                    result["suspicious_entries"].append(name)

                if ext in {".zip", ".rar", ".7z"}:
                    result["nested_archives"].append(name)

            if result["suspicious_entries"]:
                add_finding(findings, "medium", "Executable or script inside archive",
                            ", ".join(result["suspicious_entries"][:20]))

            if result["nested_archives"]:
                add_finding(findings, "low", "Nested archives found",
                            ", ".join(result["nested_archives"][:20]))

    except Exception as exc:
        add_finding(findings, "medium", "Archive parsing issue", str(exc))

    return result


def inspect_ooxml(data, findings):
    result = {"macro_project": False, "external_relationships": 0}

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())

            if "word/vbaProject.bin" in names or "xl/vbaProject.bin" in names:
                result["macro_project"] = True
                add_finding(findings, "medium", "VBA project present",
                            "The Office document contains a VBA project.")

            for name in names:
                if name.endswith(".rels"):
                    try:
                        content = archive.read(name)
                        count = content.count(b'TargetMode="External"')
                        result["external_relationships"] += count
                    except Exception:
                        pass

            if result["external_relationships"]:
                add_finding(findings, "low", "External document relationships",
                            f"{result['external_relationships']} external relationship(s) found.")

    except Exception as exc:
        add_finding(findings, "medium", "Office document parsing issue", str(exc))

    return result


def inspect_ole(data, findings):
    result = {}

    try:
        from oletools.olevba import VBA_Parser

        parser = VBA_Parser("uploaded_document", data=data)

        result["contains_macros"] = parser.detect_vba_macros()

        if result["contains_macros"]:
            add_finding(findings, "medium", "VBA macros present",
                        "The legacy Office document contains VBA macros.")

            try:
                analysis = parser.analyze_macros()
                suspicious = [
                    item[1] for item in analysis
                    if len(item) > 1 and item[1]
                ]
                if suspicious:
                    add_finding(findings, "medium",
                                "Macro analysis indicators",
                                ", ".join(sorted(set(suspicious))[:20]))
            except Exception:
                pass

        parser.close()

    except Exception as exc:
        add_finding(findings, "low", "OLE inspection incomplete", str(exc))

    return result


def scan_file(filename, data):
    if not data:
        raise ValueError("The uploaded file is empty.")

    if len(data) > MAX_FILE_SIZE:
        raise ValueError("File exceeds the 25 MB upload limit.")

    findings = []
    file_type, extension_matches = identify_type(data, filename)

    result = {
        "filename": os.path.basename(filename),
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "detected_type": file_type,
        "extension_matches_type": extension_matches,
        "analysis": {},
        "findings": findings,
        "assessment": "No suspicious indicators found by the checks performed",
        "disclaimer": (
            "Static analysis only. This is not proof that a file is safe "
            "or malicious. No file was executed."
        )
    }

    # Recognise the harmless EICAR antivirus test pattern.
    # This is a test signature, not a finding of real malware.
    if EICAR_TEST_PATTERN in data:
        add_finding(
            findings,
            "medium",
            "EICAR antivirus test signature",
            "The harmless EICAR test pattern was detected. "
            "This is an antivirus test sample, not real malware."
        )
        result["detected_type"] = "EICAR antivirus test pattern"
        result["extension_matches_type"] = True
        result["analysis"] = {
            "signature": "EICAR test pattern",
            "is_real_malware": False,
            "execution_performed": False
        }
        result["verdict"] = "EICAR_TEST_SIGNATURE"
        result["assessment"] = (
            "EICAR test signature detected. This is a harmless antivirus "
            "test pattern, not real malware."
        )
        return result

    if not extension_matches:
        add_finding(findings, "medium", "File type and extension mismatch",
                    "The file signature does not match its filename extension.")

    ext = os.path.splitext(filename.lower())[1]

    if data.startswith(b"MZ"):
        result["analysis"] = inspect_pe(data, findings)

    elif data.startswith(b"%PDF-"):
        result["analysis"] = inspect_pdf(data, findings)

    elif data.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                names = set(archive.namelist())

            if any(name.startswith("word/") for name in names):
                result["analysis"] = inspect_ooxml(data, findings)
                result["detected_type"] = "Word OOXML document"
            elif any(name.startswith("xl/") for name in names):
                result["analysis"] = inspect_ooxml(data, findings)
                result["detected_type"] = "Excel OOXML document"
            elif any(name.startswith("ppt/") for name in names):
                result["analysis"] = inspect_ooxml(data, findings)
                result["detected_type"] = "PowerPoint OOXML document"
            else:
                result["analysis"] = inspect_zip(data, findings)
        except zipfile.BadZipFile:
            add_finding(findings, "medium", "Invalid ZIP structure",
                        "The file has a ZIP signature but could not be opened.")

    elif data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        result["analysis"] = inspect_ole(data, findings)

    elif file_type.endswith("image"):
        result["analysis"] = {
            "inspection": "File signature recognised; deep image analysis not implemented."
        }

    elif ext in SCRIPT_EXTENSIONS:
        add_finding(findings, "low", "Script file",
                    "Script content was not executed or deeply analysed.")

    if findings:
        result["verdict"] = "SUSPICIOUS"
        result["assessment"] = "Suspicious indicators found; manual review recommended"
    else:
        result["verdict"] = "NO_THREATS_DETECTED"
        result["assessment"] = (
            "No suspicious indicators were detected by the checks performed. "
            "This does not guarantee that the file is safe."
        )

    return result
