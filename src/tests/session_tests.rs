use crate::session::Session;
use crate::types::Message;

#[test]
fn session_lifecycle_and_serde_smoke() {
    let mut s = Session::new(Some("Test"), Some("gpt-4"));
    assert!(!s.id.is_empty() && s.messages.is_empty());
    let t0 = s.updated_at;
    s.add_message(Message::user("Hello"));
    assert!(s.updated_at > t0 && s.messages.len() == 1);
    s.set_title(Some("Renamed"));
    s.set_model(Some("gpt-5"));
    assert_eq!(
        (s.title.as_deref(), s.model.as_deref()),
        (Some("Renamed"), Some("gpt-5"))
    );
    s.replace_messages(vec![Message::system("sys"), Message::user("hi")]);
    assert_eq!(s.messages.len(), 2);
    let raw = serde_json::to_string(&s).unwrap();
    let d: Session = serde_json::from_str(&raw).unwrap();
    assert_eq!((&s.id, &s.title, &s.model), (&d.id, &d.title, &d.model));
    assert_eq!(s.messages.len(), d.messages.len());
}
