import argparse
import json
import logging
from ocr_label_line_tracer import SiteMapAnalyzer, Config, PDFProcessor

def setup_logging(debug_mode: bool):
    level = logging.DEBUG if debug_mode else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf_filename", type=str)
    parser.add_argument("--pages", type=int, nargs='+', help="Specific page numbers to process")
    parser.add_argument("--debug-img", action="store_true", help="Generate debug images")
    parser.add_argument("--debug", action="store_true", help="Enable verbose diagnostic logs")
    parser.add_argument("--output-json", type=str, default="output_data.json")
    args = parser.parse_args()

    setup_logging(args.debug)
    
    config = Config()
    if args.pages:
        config.page_numbers = args.pages
    if args.debug_img:
        config.export_debug_image = True

    analyzer = SiteMapAnalyzer(config)
    
    try:
        doc = PDFProcessor.load_document(args.pdf_filename)
    except Exception as e:
        logging.error(f"Failed to load PDF: {e}")
        return

    final_payload = {"pages": []}
    global_id_counter = 1

    for page_num in config.page_numbers:
        logging.info(f"Processing page {page_num}...")
        
        try:
            results = analyzer.process_page(doc, page_num)
        except Exception as e:
            logging.error(f"Failed processing page {page_num}: {e}")
            continue

        extracted_targets = []
        
        for res in results:
            if not res.is_successful or not res.terminal_point:
                continue
                
            base_kw = "meter"
            for kw in config.target_keywords:
                if kw.split()[0] in res.target_text:
                    base_kw = kw.replace(" ", "_")
                    break
                    
            item_id = f"{base_kw}_{global_id_counter}"
            global_id_counter += 1
            
            target_data = {
                "id": item_id,
                "label_text": res.target_text,
                "floor_number": 0,
                "label_bbox": {
                    "x0": round(res.bbox.x0, 2),
                    "y0": round(res.bbox.y0, 2),
                    "x1": round(res.bbox.x1, 2),
                    "y1": round(res.bbox.y1, 2)
                },
                "terminal_coordinate": {
                    "x": round(res.terminal_point.x, 2),
                    "y": round(res.terminal_point.y, 2)
                }
            }
            extracted_targets.append(target_data)
            
        final_payload["pages"].append({
            "page_num": page_num,
            "extracted_targets": extracted_targets
        })

    with open(args.output_json, 'w') as f:
        json.dump(final_payload, f, indent=2)
        
    logging.info(f"Pipeline complete. Data exported to {args.output_json}")

if __name__ == "__main__":
    main()