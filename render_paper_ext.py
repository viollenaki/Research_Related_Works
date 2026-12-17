import pypdfium2 as pdfium

pdf = pdfium.PdfDocument("Why_Quantum_Neural_Networks_Are_Hard_to_Train_with_Section3.pdf")
print("Total pages in extended paper:", len(pdf))
for i in range(len(pdf)):
    img = pdf[i].render(scale=2.5).to_pil()
    img_path = f"paper_ext_page_{i+1}.png"
    img.save(img_path)
    print(f"Saved {img_path}")
