import resend

resend.api_key = "re_YF4fntsN_9zo128Nb1oK8cuj9YxZpRAGo"

r = resend.Emails.send({
  "from": "onboarding@resend.dev",
  "to": "kodlingepranav3@gmail.com",
  "subject": "Hello World",
  "html": "<p>Congrats on sending your <strong>first email</strong>!</p>"
})