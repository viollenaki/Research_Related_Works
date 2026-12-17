import pypdfium2 as pdfium

pdf = pdfium.PdfDocument("Why_Quantum_Neural_Networks_Are_Hard_to_Train_with_Section3.pdf")
print("Total pages in extended paper:", len(pdf))
