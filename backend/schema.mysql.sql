-- Target normalized MySQL 8 schema. The pilot currently persists prediction_events.
CREATE TABLE users (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  email VARCHAR(254) NOT NULL UNIQUE,
  role VARCHAR(24) NOT NULL,
  created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
);
CREATE TABLE locations (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  state_code VARCHAR(16) NOT NULL,
  district_code VARCHAR(20) NOT NULL,
  boundary_version VARCHAR(32) NOT NULL,
  state_name VARCHAR(120) NOT NULL,
  district_name VARCHAR(120) NOT NULL,
  latitude DECIMAL(9,6), longitude DECIMAL(9,6),
  UNIQUE KEY ux_location (state_code, district_code, boundary_version)
);
CREATE TABLE farmers (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  user_id BIGINT NOT NULL UNIQUE,
  location_id BIGINT NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id),
  FOREIGN KEY (location_id) REFERENCES locations(id)
);
CREATE TABLE holdings (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  farmer_id BIGINT NOT NULL,
  area_ha DECIMAL(12,4) NOT NULL CHECK (area_ha > 0),
  FOREIGN KEY (farmer_id) REFERENCES farmers(id)
);
CREATE TABLE crops (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  code VARCHAR(32) NOT NULL UNIQUE,
  name VARCHAR(120) NOT NULL
);
CREATE TABLE crop_varieties (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  crop_id BIGINT NOT NULL,
  name VARCHAR(120) NOT NULL,
  UNIQUE KEY ux_variety (crop_id, name),
  FOREIGN KEY (crop_id) REFERENCES crops(id)
);
CREATE TABLE mandis (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  location_id BIGINT NOT NULL,
  name VARCHAR(160) NOT NULL,
  latitude DECIMAL(9,6), longitude DECIMAL(9,6),
  INDEX ix_mandi_district (location_id, name),
  FOREIGN KEY (location_id) REFERENCES locations(id)
);
CREATE TABLE sources (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  code VARCHAR(60) NOT NULL UNIQUE,
  license_uri VARCHAR(1000),
  canonical_uri VARCHAR(1000) NOT NULL
);
CREATE TABLE source_snapshots (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  source_id BIGINT NOT NULL,
  sha256 CHAR(64) NOT NULL,
  uri VARCHAR(1000) NOT NULL,
  fetched_at DATETIME(6) NOT NULL,
  mode ENUM('live','historical','demo') NOT NULL,
  UNIQUE KEY ux_snapshot (source_id, sha256),
  FOREIGN KEY (source_id) REFERENCES sources(id)
);
CREATE TABLE historical_crop_yields (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  location_id BIGINT NOT NULL, crop_id BIGINT NOT NULL, snapshot_id BIGINT NOT NULL,
  season VARCHAR(24) NOT NULL, agricultural_year SMALLINT NOT NULL,
  area_ha DECIMAL(15,3) NOT NULL CHECK (area_ha > 0),
  production_t DECIMAL(18,3) NOT NULL CHECK (production_t >= 0),
  available_at DATETIME(6) NOT NULL,
  UNIQUE KEY ux_yield_natural (location_id, crop_id, season, agricultural_year, snapshot_id),
  INDEX ix_yield_crop_year (crop_id, agricultural_year, available_at),
  FOREIGN KEY (location_id) REFERENCES locations(id), FOREIGN KEY (crop_id) REFERENCES crops(id),
  FOREIGN KEY (snapshot_id) REFERENCES source_snapshots(id)
);
CREATE TABLE historical_mandi_prices (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  mandi_id BIGINT NOT NULL, variety_id BIGINT NOT NULL, snapshot_id BIGINT NOT NULL,
  grade VARCHAR(80) NOT NULL DEFAULT 'unknown', market_date DATE NOT NULL,
  min_inr_q DECIMAL(14,2) NOT NULL CHECK (min_inr_q > 0),
  modal_inr_q DECIMAL(14,2) NOT NULL,
  max_inr_q DECIMAL(14,2) NOT NULL,
  available_at DATETIME(6) NOT NULL,
  CHECK (min_inr_q <= modal_inr_q AND modal_inr_q <= max_inr_q),
  UNIQUE KEY ux_price_natural (mandi_id, variety_id, grade, market_date, snapshot_id),
  INDEX ix_price_recency (mandi_id, variety_id, grade, available_at),
  FOREIGN KEY (mandi_id) REFERENCES mandis(id), FOREIGN KEY (variety_id) REFERENCES crop_varieties(id),
  FOREIGN KEY (snapshot_id) REFERENCES source_snapshots(id)
);
CREATE TABLE mandi_arrivals (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  mandi_id BIGINT NOT NULL, crop_id BIGINT NOT NULL, snapshot_id BIGINT NOT NULL,
  market_date DATE NOT NULL, arrivals_t DECIMAL(16,3) NOT NULL CHECK (arrivals_t >= 0),
  available_at DATETIME(6) NOT NULL,
  UNIQUE KEY ux_arrival_natural (mandi_id, crop_id, market_date, snapshot_id),
  FOREIGN KEY (mandi_id) REFERENCES mandis(id), FOREIGN KEY (crop_id) REFERENCES crops(id),
  FOREIGN KEY (snapshot_id) REFERENCES source_snapshots(id)
);
CREATE TABLE weather_observations (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  location_id BIGINT NOT NULL, snapshot_id BIGINT NOT NULL, observation_date DATE NOT NULL,
  temp_mean_c DECIMAL(6,2), rainfall_mm DECIMAL(10,3), humidity_pct DECIMAL(5,2),
  available_at DATETIME(6) NOT NULL,
  UNIQUE KEY ux_weather_obs (location_id, observation_date, snapshot_id),
  FOREIGN KEY (location_id) REFERENCES locations(id), FOREIGN KEY (snapshot_id) REFERENCES source_snapshots(id)
);
CREATE TABLE soil_information (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  holding_id BIGINT NOT NULL, sampled_at DATE NOT NULL, depth_cm SMALLINT,
  ph DECIMAL(4,2), lab_method VARCHAR(100), nutrients JSON NOT NULL,
  INDEX ix_soil_recency (holding_id, sampled_at),
  FOREIGN KEY (holding_id) REFERENCES holdings(id)
);
CREATE TABLE cultivation_costs (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  location_id BIGINT NOT NULL, crop_id BIGINT NOT NULL, snapshot_id BIGINT NOT NULL,
  year SMALLINT NOT NULL, season VARCHAR(24) NOT NULL, cost_concept VARCHAR(24) NOT NULL,
  cost_inr_ha DECIMAL(14,2) NOT NULL CHECK (cost_inr_ha >= 0),
  UNIQUE KEY ux_cost_natural (location_id, crop_id, year, season, cost_concept, snapshot_id),
  FOREIGN KEY (location_id) REFERENCES locations(id), FOREIGN KEY (crop_id) REFERENCES crops(id),
  FOREIGN KEY (snapshot_id) REFERENCES source_snapshots(id)
);
CREATE TABLE prediction_history (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  user_id BIGINT, location_id BIGINT, crop_id BIGINT, mandi_id BIGINT, snapshot_id BIGINT,
  task VARCHAR(40) NOT NULL, model_version VARCHAR(120) NOT NULL,
  origin_at DATETIME(6) NOT NULL, target_date DATE, source_mode VARCHAR(24) NOT NULL,
  request_payload JSON NOT NULL, result_payload JSON NOT NULL,
  INDEX ix_prediction_monitor (task, model_version, target_date),
  INDEX ix_prediction_user (user_id, origin_at),
  FOREIGN KEY (user_id) REFERENCES users(id), FOREIGN KEY (location_id) REFERENCES locations(id),
  FOREIGN KEY (crop_id) REFERENCES crops(id), FOREIGN KEY (mandi_id) REFERENCES mandis(id),
  FOREIGN KEY (snapshot_id) REFERENCES source_snapshots(id)
);
CREATE TABLE agent_conversations (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  user_id BIGINT NOT NULL, created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  INDEX ix_conversation_user (user_id, created_at),
  FOREIGN KEY (user_id) REFERENCES users(id)
);
CREATE TABLE agent_messages (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  conversation_id BIGINT NOT NULL, role VARCHAR(20) NOT NULL, body TEXT NOT NULL,
  graph_trace JSON, created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  INDEX ix_message_conversation (conversation_id, id),
  FOREIGN KEY (conversation_id) REFERENCES agent_conversations(id)
);
CREATE TABLE research_documents (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  source_id BIGINT NOT NULL, title VARCHAR(300) NOT NULL, canonical_uri VARCHAR(1000) NOT NULL,
  sha256 CHAR(64) NOT NULL, language_code VARCHAR(12) NOT NULL,
  published_on DATE, intended_region VARCHAR(120), rights VARCHAR(200), active BOOLEAN NOT NULL,
  UNIQUE KEY ux_research_doc (source_id, sha256),
  FOREIGN KEY (source_id) REFERENCES sources(id)
);
CREATE TABLE research_chunks (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  document_id BIGINT NOT NULL, page_number INT NOT NULL, ordinal INT NOT NULL,
  content TEXT NOT NULL, vector_key VARCHAR(160) NOT NULL UNIQUE,
  UNIQUE KEY ux_research_chunk (document_id, page_number, ordinal),
  FOREIGN KEY (document_id) REFERENCES research_documents(id)
);
