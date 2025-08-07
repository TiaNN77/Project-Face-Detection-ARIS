// Arduino code ตัวอย่าง
const int ledPin = 13;

void setup() {
  pinMode(ledPin, OUTPUT);
  Serial.begin(9600);
}

void loop() {
  if (Serial.available()) {
    char command = Serial.read();
    if (command == '1') {
      digitalWrite(ledPin, HIGH); // เปิด LED
    } else if (command == '0') {
      digitalWrite(ledPin, LOW); // ปิด LED
    }
  }
}