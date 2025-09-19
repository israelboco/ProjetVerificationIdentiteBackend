from modules.ocr_module import OCRProcessor
p = OCRProcessor()
with open('test_document.png','rb') as f:
    data = f.read()
res, err = p.extract_text_from_image(data)
print('ERR:', err)
if res:
    print('DOCTYPE:', res.get('document_type'))
    print('RAW_SNIPPET:', res.get('raw_text')[:300])
    print('STRUCT:', res.get('structured_data'))
