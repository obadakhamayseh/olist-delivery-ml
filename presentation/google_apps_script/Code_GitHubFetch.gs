function doGet() {
  var url = 'https://raw.githubusercontent.com/obadakhamayseh/olist-delivery-ml/main/presentation/Group6_Interface_Online.html';
  var html = UrlFetchApp.fetch(url, { muteHttpExceptions: true }).getContentText();
  return HtmlService.createHtmlOutput(html)
    .setTitle('Olist Dispatch Desk - Group 6 Demo')
    .setXFrameOptionsMode(HtmlService.XFrameOptionsMode.ALLOWALL)
    .addMetaTag('viewport', 'width=device-width, initial-scale=1');
}
