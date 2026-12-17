$word = New-Object -ComObject Word.Application
$word.Visible = $false
try {
    $files = @(
        "Section_3_Empirical_Results_Task_1.docx",
        "Why_Quantum_Neural_Networks_Are_Hard_to_Train_with_Section3.docx"
    )
    foreach ($fn in $files) {
        $docPath = (Resolve-Path $fn).Path
        $pdfPath = [System.IO.Path]::ChangeExtension($docPath, ".pdf")
        Write-Host "Converting $fn -> $pdfPath..."
        $doc = $word.Documents.Open($docPath)
        $wdFormatPDF = 17
        $doc.SaveAs([ref]$pdfPath, [ref]$wdFormatPDF)
        $doc.Close()
        Write-Host "Done: $fn"
    }
} finally {
    $word.Quit()
}
