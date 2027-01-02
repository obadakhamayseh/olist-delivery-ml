function doGet() {
  return HtmlService.createHtmlOutputFromFile('Index')
    .setTitle('Olist Dispatch Desk - Group 6 Demo')
    .setXFrameOptionsMode(HtmlService.XFrameOptionsMode.ALLOWALL)
    .addMetaTag('viewport', 'width=device-width, initial-scale=1');
}
