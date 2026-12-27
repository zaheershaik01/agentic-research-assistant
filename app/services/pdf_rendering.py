from io import BytesIO


class PDFRenderingError(Exception):
    pass


def extract_pdf_text_and_scan_images(pdf_bytes: bytes) -> tuple[list[str], dict[int, bytes]]:
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(pdf_bytes)
        page_texts: list[str] = []
        scan_images: dict[int, bytes] = {}
        try:
            for page_index in range(len(pdf)):
                page = pdf[page_index]
                try:
                    text_page = page.get_textpage()
                    try:
                        text = text_page.get_text_range().strip()
                    finally:
                        text_page.close()

                    useful_characters = sum(character.isalnum() for character in text)
                    if useful_characters >= 40:
                        page_texts.append(text)
                        continue

                    image = page.render(scale=1.5).to_pil()
                    output = BytesIO()
                    image.save(output, format="PNG", optimize=True)
                    scan_images[page_index + 1] = output.getvalue()
                    page_texts.append("")
                finally:
                    page.close()
        finally:
            pdf.close()
    except Exception as exc:
        raise PDFRenderingError("Could not read or render the PDF pages.") from exc

    if not page_texts:
        raise PDFRenderingError("The PDF contains no readable pages.")
    return page_texts, scan_images
