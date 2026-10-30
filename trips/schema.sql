BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS trips (
 trip_id TEXT PRIMARY KEY,
 created_at_us INTEGER NOT NULL,
 started_at_us INTEGER NOT NULL CHECK(started_at_us > 0),
 ended_at_us INTEGER,
 state TEXT NOT NULL CHECK(state IN ('STARTING','RECORDING','PAUSED','COMPLETED','FAILED')),
 segment INTEGER NOT NULL DEFAULT 0,
 boundary_us INTEGER NOT NULL,
 revision INTEGER NOT NULL DEFAULT 0,
 summary_json TEXT NOT NULL,
 summary_sha256 TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_trip ON trips((1)) WHERE state IN ('STARTING','RECORDING');
CREATE INDEX IF NOT EXISTS history_order ON trips(started_at_us DESC, trip_id DESC);
CREATE TABLE IF NOT EXISTS routes (
 trip_id TEXT NOT NULL REFERENCES trips(trip_id),
 route_id TEXT NOT NULL,
 payload_json TEXT NOT NULL,
 sha256 TEXT NOT NULL,
 PRIMARY KEY(trip_id,route_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS predictions (
 trip_id TEXT NOT NULL REFERENCES trips(trip_id),
 prediction_id TEXT NOT NULL,
 timestamp_us INTEGER NOT NULL,
 version_key TEXT NOT NULL,
 first_sample_us INTEGER NOT NULL,
 payload_json TEXT NOT NULL,
 sha256 TEXT NOT NULL,
 PRIMARY KEY(trip_id,prediction_id),
 UNIQUE(trip_id,version_key,timestamp_us)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS samples (
 trip_id TEXT NOT NULL REFERENCES trips(trip_id),
 timestamp_us INTEGER NOT NULL,
 sample_id TEXT NOT NULL UNIQUE,
 segment INTEGER NOT NULL,
 received_at_us INTEGER NOT NULL,
 route_id TEXT,
 prediction_id TEXT,
 payload_json TEXT NOT NULL,
 sha256 TEXT NOT NULL,
 PRIMARY KEY(trip_id,timestamp_us),
 FOREIGN KEY(trip_id,route_id) REFERENCES routes(trip_id,route_id),
 FOREIGN KEY(trip_id,prediction_id) REFERENCES predictions(trip_id,prediction_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS events (
 event_id TEXT PRIMARY KEY,
 trip_id TEXT NOT NULL REFERENCES trips(trip_id),
 timestamp_us INTEGER NOT NULL,
 kind TEXT NOT NULL,
 payload_json TEXT NOT NULL,
 sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS event_history ON events(trip_id,timestamp_us,event_id);
CREATE TRIGGER IF NOT EXISTS immutable_identity BEFORE UPDATE ON trips
WHEN NEW.trip_id != OLD.trip_id OR NEW.created_at_us != OLD.created_at_us
 OR NEW.started_at_us != OLD.started_at_us OR OLD.state IN ('COMPLETED','FAILED')
BEGIN SELECT RAISE(ABORT,'immutable trip identity or terminal record'); END;
CREATE TRIGGER IF NOT EXISTS valid_transition BEFORE UPDATE OF state ON trips
WHEN NOT (NEW.state=OLD.state OR
 (OLD.state='STARTING' AND NEW.state IN ('RECORDING','PAUSED','FAILED')) OR
 (OLD.state='RECORDING' AND NEW.state IN ('PAUSED','COMPLETED','FAILED')) OR
 (OLD.state='PAUSED' AND NEW.state IN ('RECORDING','COMPLETED','FAILED')))
BEGIN SELECT RAISE(ABORT,'invalid trip transition'); END;
CREATE TRIGGER IF NOT EXISTS no_trip_delete BEFORE DELETE ON trips
BEGIN SELECT RAISE(ABORT,'trip deletion is not supported'); END;
CREATE TRIGGER IF NOT EXISTS immutable_samples_update BEFORE UPDATE ON samples
BEGIN SELECT RAISE(ABORT,'immutable trip record'); END;
CREATE TRIGGER IF NOT EXISTS immutable_samples_delete BEFORE DELETE ON samples
BEGIN SELECT RAISE(ABORT,'immutable trip record'); END;
CREATE TRIGGER IF NOT EXISTS immutable_predictions_update BEFORE UPDATE ON predictions
BEGIN SELECT RAISE(ABORT,'immutable trip record'); END;
CREATE TRIGGER IF NOT EXISTS immutable_predictions_delete BEFORE DELETE ON predictions
BEGIN SELECT RAISE(ABORT,'immutable trip record'); END;
CREATE TRIGGER IF NOT EXISTS immutable_routes_update BEFORE UPDATE ON routes
BEGIN SELECT RAISE(ABORT,'immutable trip record'); END;
CREATE TRIGGER IF NOT EXISTS immutable_routes_delete BEFORE DELETE ON routes
BEGIN SELECT RAISE(ABORT,'immutable trip record'); END;
CREATE TRIGGER IF NOT EXISTS immutable_events_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT,'immutable trip record'); END;
CREATE TRIGGER IF NOT EXISTS immutable_events_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT,'immutable trip record'); END;
PRAGMA user_version=1;
COMMIT;
